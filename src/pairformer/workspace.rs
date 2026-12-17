//! Reuse activation buffers across layers and bind each operation to its live range.
#[cfg(test)]
use super::Pairformer;
use super::{
    kernels::Kernels,
    layout::{PAIR_BYTES, bands, pages, pair_split},
};
#[cfg(test)]
use crate::gpu::Gpu;
use crate::gpu::{Dispatch, Kernel, buffer, init, linear};
use wgpu::{Buffer, BufferBinding, BufferUsages as Usage, Device};

// Bound the staging window independently of the size of the pair tensor.
#[cfg(test)]
const READBACK_WINDOW: u64 = 8 * 1024 * 1024;

// A slot binds only the active range. Large jobs pack two adjacent scratch
// slots per allocation so a 64-channel template can use the entire buffer.
struct Slot {
    buffer: Buffer,
    offset: u64,
    size: u64,
}
impl Slot {
    fn view(&self) -> BufferBinding<'_> {
        BufferBinding {
            buffer: &self.buffer,
            offset: self.offset,
            size: std::num::NonZeroU64::new(self.size),
        }
    }
}

struct Page {
    count: u32,
    pair: Slot,
    normalized: Slot,
    // Local range, global pair offset, first channel in the current AB projection.
    regions: Vec<Buffer>,
}
struct Window {
    height: u32,
    page: usize,
    offset: u64,
    params: Buffer,
}
pub(crate) struct Workspace {
    pub(super) n: u32,
    pages: Vec<Page>,
    windows: Vec<Window>,
    planes: Vec<Slot>,
    left: Slot,
    right: Slot,
    #[cfg(test)]
    readback: Buffer,
    single: Buffer,
    attention: Buffer,
    pub(crate) pair_mask: Buffer,
    pub(crate) sequence_mask: Buffer,
    pub(crate) bias: Buffer,
}
impl Workspace {
    pub(crate) fn new(d: &Device, n: u32, tracks: Option<(&[Buffer; 2], &Buffer)>) -> Self {
        let nn = u64::from(n);
        let s = nn * 384 * 4;
        let num = pages(n);

        let band_size = u64::from(n.div_ceil(num)) * nn * 512;
        let storage = Usage::STORAGE;
        let mask = storage | Usage::COPY_DST;
        let state = mask | Usage::COPY_SRC;
        let temp = |name, bytes| buffer(d, name, bytes, storage, false);
        let params =
            |values: [u32; 4]| init(d, "region", bytemuck::cast_slice(&values), Usage::UNIFORM);
        let grouped = tracks.is_some() && num == 4;
        let slots = |name, count: u32, size: u64| {
            let width = if grouped { 2 } else { 1 };
            (0..count / width).flat_map(move |_| {
                let buffer = temp(name, size * u64::from(width));
                (0..width).map(move |i| Slot {
                    buffer: buffer.clone(),
                    offset: u64::from(i) * size,
                    size,
                })
            })
        };
        let norm_size = band_size.max(nn.div_ceil(4) * 1536 * 16);
        let pages = bands(n, num)
            .zip(slots("normalized", num, norm_size))
            .map(|((start, height), normalized)| {
                let count = height * n;
                let size = u64::from(count) * 512;
                let (buffer, offset) = match tracks {
                    Some((z, _)) => {
                        let split = pair_split(n);
                        let side = usize::from(start >= split);
                        (z[side].clone(), u64::from(start % split) * nn * PAIR_BYTES)
                    }
                    None => (buffer(d, "pair", size, state, false), 0),
                };
                Page {
                    count,
                    pair: Slot {
                        buffer,
                        offset,
                        size,
                    },
                    normalized,
                    regions: (0..num)
                        .map(|i| params([0, count, start * n, i * 32]))
                        .collect(),
                }
            })
            .collect();
        let windows = bands(n, num.max(2))
            .enumerate()
            .map(|(i, (start, height))| {
                let local = if num == 1 { start } else { 0 };
                Window {
                    height,
                    page: if num == 1 { 0 } else { i },
                    offset: u64::from(local) * nn * 512,
                    params: params([start, height, local, 0]),
                }
            })
            .collect();
        // Empty slots also give the single-page transpose distinct unused
        // bindings. No writable aliases or optional binding arrays are needed.
        let mut planes: Vec<_> = slots("contracted", num.min(2), band_size).collect();
        if num == 1 {
            planes.extend(slots("unused", 3, 4));
        }
        let (left, right) = if num == 1 {
            let size = 2 * nn.div_ceil(2) * nn * 512;
            (
                Slot {
                    buffer: temp("left / Q", size),
                    offset: 0,
                    size,
                },
                Slot {
                    buffer: temp("right", band_size),
                    offset: 0,
                    size: band_size,
                },
            )
        } else {
            let mut ab = slots("triangle AB", 2, band_size);
            (ab.next().unwrap(), ab.next().unwrap())
        };
        Self {
            n,
            pages,
            windows,
            planes,
            left,
            right,
            #[cfg(test)]
            readback: buffer(
                d,
                "pair + single readback",
                (nn * nn * 512).min(READBACK_WINDOW) + s,
                Usage::COPY_DST | Usage::MAP_READ,
                false,
            ),
            single: tracks.map_or_else(
                || buffer(d, "single", s, state, false),
                |(_, single)| single.clone(),
            ),
            attention: temp("attention", s),
            pair_mask: buffer(d, "pair mask", nn * nn * 4, mask, false),
            sequence_mask: buffer(d, "seq mask", nn * 4, mask, false),
            bias: temp("grid bias / single gate", (nn * nn * 16).max(s)),
        }
    }
    // Template and MSA dispatches precede all 128-channel operations.
    // They can use the full allocation behind each pair of page slots.
    pub(crate) fn track_buffers(&self) -> [&Buffer; 4] {
        let last = if self.pages.len() == 1 {
            &self.right.buffer
        } else {
            &self.pages[2].normalized.buffer
        };
        let buffers = [
            &self.pages[0].normalized.buffer,
            &self.left.buffer,
            &self.planes[0].buffer,
            last,
        ];
        debug_assert!(
            buffers
                .iter()
                .all(|b| b.size() >= u64::from(self.n * self.n) * 64 * 4)
        );
        buffers
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> u64 {
        let slots = [&self.left, &self.right]
            .into_iter()
            .chain(&self.planes)
            .chain(self.pages.iter().flat_map(|p| [&p.pair, &p.normalized]));
        let buffers = [
            &self.readback,
            &self.single,
            &self.attention,
            &self.pair_mask,
            &self.sequence_mask,
            &self.bias,
        ]
        .into_iter()
        .chain(self.windows.iter().map(|w| &w.params))
        .chain(self.pages.iter().flat_map(|p| &p.regions));
        slots.map(|s| s.size).sum::<u64>() + buffers.map(Buffer::size).sum::<u64>()
    }

    pub(crate) fn bind(
        &self,
        d: &Device,
        k: &Kernels,
        attention: &[Kernel; 2],
        [out, input, grid1, grid2, transition]: [BufferBinding<'_>; 5],
        single_track: Option<[BufferBinding<'_>; 3]>,
    ) -> Vec<Dispatch> {
        let n = self.n;
        let num = pages(n);
        let one = |x| [x, 1, 1];
        let rows = |p: &Page| linear(p.count.div_ceil(8));
        let tiles = n.div_ceil(32);
        let mut ops = Vec::new();
        let mut run = |kernel: &Kernel, grid, views: &[BufferBinding<'_>]| {
            ops.push(kernel.bind(d, grid, views));
        };
        let view = Buffer::as_entire_buffer_binding;
        let (b, c) = (self.left.view(), self.right.view());
        let [s, pm, sm, f, bias] = [
            &self.single,
            &self.pair_mask,
            &self.sequence_mask,
            &self.attention,
            &self.bias,
        ]
        .map(view);
        // In the four-page schedule the last two contractions reuse the
        // normalization buffers of pages 3 and 2, respectively.
        let planes = if num == 1 {
            std::array::from_fn(|i| self.planes[i].view())
        } else {
            [
                self.planes[0].view(),
                self.planes[1].view(),
                self.pages[3].normalized.view(),
                self.pages[2].normalized.view(),
            ]
        };
        let [e, e1, e2, e3] = planes.clone();
        macro_rules! send {
            ($pipe:expr,$size:expr,$($b:expr),+ $(,)?) => {run($pipe,$size,&[$(($b).clone()),+])}
        }
        fn region(p: &Page) -> &Buffer {
            &p.regions[0]
        }
        for (tri, contract) in [(out, &k.triangle[0]), (input, &k.triangle[1])] {
            macro_rules! normalize {
                ($p:expr, $dst:expr) => {
                    send!(
                        &k.triangle_norm,
                        rows($p),
                        $p.pair.view(),
                        tri,
                        $dst,
                        view(region($p))
                    )
                };
            }
            for p in &self.pages {
                normalize!(p, p.normalized.view());
            }
            // Build all rows of one channel plane before contracting. The
            // reduction still spans all N tokens, including page boundaries.
            for (i, dst) in planes.iter().take(num as usize).enumerate() {
                for (j, p) in self.pages.iter().enumerate() {
                    // Once plane 2 occupies page 3, recover its normalized rows
                    // in page 2 after AB has consumed that page for the last time.
                    let a = if i == 3 && j == 3 {
                        normalize!(p, dst);
                        dst.clone()
                    } else {
                        p.normalized.view()
                    };
                    send!(
                        &k.triangle_ab,
                        [4 / num, p.count.div_ceil(64), 1],
                        a,
                        pm,
                        tri,
                        b,
                        c,
                        view(&p.regions[i])
                    );
                }
                send!(contract, [tiles, tiles, 128 / num], b, c, dst);
            }
            for (j, p) in self.pages.iter().enumerate() {
                let r = view(region(p));
                // The right AB buffer is now free. Recover only the two
                // overwritten pages, while all four planes stay live.
                let a = if j >= 2 {
                    normalize!(p, c);
                    c.clone()
                } else {
                    p.normalized.view()
                };
                send!(&k.triangle_hidden, rows(p), e, tri, b, e1, e2, e3, r);
                send!(
                    &k.triangle_project,
                    [2, p.count.div_ceil(64), 1],
                    a,
                    b,
                    tri,
                    p.pair.view(),
                    r
                );
            }
        }
        let span = |buf, offset, size| BufferBinding {
            buffer: buf,
            offset,
            size: std::num::NonZeroU64::new(size),
        };
        let (q, key, v, gate, extra) = if num == 1 {
            let half = self.left.size / 2;
            (
                span(&self.left.buffer, 0, half),
                span(&self.left.buffer, half, half),
                c.clone(),
                e.clone(),
                [e1, e2, e3],
            )
        } else {
            (
                b.clone(),
                c.clone(),
                e.clone(),
                e1,
                std::array::from_fn(|i| self.pages[i + 1].pair.view()),
            )
        };
        let [z1, z2, z3] = extra;
        for (grid, attend, transposed) in
            [(grid1, &attention[0], false), (grid2, &attention[1], true)]
        {
            // Complete the global bias before changing any row in place.
            for p in &self.pages {
                let r = view(region(p));
                let a = p.normalized.view();
                send!(&k.grid_norm, rows(p), p.pair.view(), grid, a, r);
                send!(&k.grid_bias, linear(p.count.div_ceil(64)), a, grid, bias, r);
            }
            for win in &self.windows {
                let p = &self.pages[win.page];
                let block = linear((n * win.height).div_ceil(8));
                let u = view(&win.params);
                let window = span(
                    &p.normalized.buffer,
                    p.normalized.offset + win.offset,
                    u64::from(n * win.height) * 512,
                );
                let z0 = self.pages[0].pair.view();
                if transposed {
                    send!(&k.grid_norm_t, block, z0, grid, window, u, z1, z2, z3);
                }
                send!(&k.grid_project, block, window, grid, q, key, v, gate, u);
                send!(
                    attend,
                    k.shape.grid(n, win.height),
                    q,
                    key,
                    v,
                    bias,
                    pm,
                    window,
                    u
                );
                if transposed {
                    send!(&k.grid_out_t, block, window, gate, grid, z0, u, z1, z2, z3);
                } else {
                    send!(&k.grid_out, block, window, gate, grid, p.pair.view(), u);
                }
            }
        }
        // The entire logits matrix fits in the first normalization buffer.
        let a = self.pages[0].normalized.view();

        for p in &self.pages {
            let r = view(region(p));
            let z = p.pair.view();
            send!(&k.pair_transition, rows(p), z, transition, r);
            if let Some([log, _, _]) = &single_track {
                send!(
                    &k.pair_logits,
                    linear(p.count.div_ceil(64)),
                    z,
                    *log,
                    *log,
                    a,
                    r
                );
            }
        }
        let Some([_, single, down]) = single_track else {
            return ops;
        };
        let t = n.div_ceil(4);
        send!(&k.single_project, one(3 * t), s, single, b, c, e, bias);
        send!(&k.single_attend, one(16 * n), b, c, e, a, sm, f);
        send!(&k.single_out, one(6 * t), f, bias, single, s);
        send!(&k.single_transition, [t, 12, 1], s, down, a);
        send!(&k.single_down, [t, 6, 1], a, down, s);
        ops
    }
}

#[cfg(test)]
impl Workspace {
    /// Upload once before the stack. All intermediate activations remain on the device.
    pub(super) fn upload(
        &self,
        gpu: &Gpu,
        pair: &[f32],
        single: &[f32],
        pair_mask: &[f32],
        seq_mask: &[f32],
    ) {
        assert_eq!(pair.len(), (self.n * self.n * 128) as usize);
        let mut chunks = pair.chunks(self.pages[0].count as usize * 128);
        for p in &self.pages {
            let values = chunks.next().unwrap();
            assert_eq!(values.len(), p.count as usize * 128);
            gpu.queue
                .write_buffer(&p.pair.buffer, p.pair.offset, bytemuck::cast_slice(values));
        }
        let inputs = [
            (&self.single, single),
            (&self.pair_mask, pair_mask),
            (&self.sequence_mask, seq_mask),
        ];
        for (b, values) in inputs {
            assert_eq!(values.len() as u64 * 4, b.size());
            gpu.queue.write_buffer(b, 0, bytemuck::cast_slice(values));
        }
    }

    pub(super) fn read(&self, gpu: &Gpu) -> [Vec<f32>; 2] {
        let mut pair = Vec::with_capacity((self.n * self.n * 128) as usize);
        let mut single = Vec::with_capacity((self.single.size() / 4) as usize);
        for (i, p) in self.pages.iter().enumerate() {
            let mut offset = 0;
            while offset < p.pair.size {
                let bytes = (p.pair.size - offset).min(READBACK_WINDOW);
                let last = i + 1 == self.pages.len() && offset + bytes == p.pair.size;
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(
                    &p.pair.buffer,
                    p.pair.offset + offset,
                    &self.readback,
                    0,
                    bytes,
                );
                if last {
                    enc.copy_buffer_to_buffer(
                        &self.single,
                        0,
                        &self.readback,
                        bytes,
                        self.single.size(),
                    );
                }
                gpu.queue.submit([enc.finish()]);
                let end = bytes + if last { self.single.size() } else { 0 };
                let slice = self.readback.slice(..end);
                slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
                gpu.wait();
                {
                    let data = slice.get_mapped_range().unwrap();
                    let (p, tail) =
                        bytemuck::cast_slice::<u8, f32>(&data).split_at(bytes as usize / 4);
                    pair.extend_from_slice(p);
                    single.extend_from_slice(tail);
                }
                self.readback.unmap();
                offset += bytes;
            }
        }
        [pair, single]
    }
}

#[test]
#[ignore = "requires a wgpu compute adapter"]
fn pair_transition_matches_scalar_reference() {
    // A nonzero start, one complete tile and a partial tile. Rows on either
    // side must stay untouched, including the lanes used to pad the last tile.
    const N: usize = 4;
    const C: usize = 128;
    const H: usize = 512;
    const BEGIN: usize = 2;
    const END: usize = 15;
    let mut seed = 41u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.0 - 0.5
    };
    let pair: Vec<_> = (0..N * N * C).map(|_| sample()).collect();
    let weights: Vec<_> = (0..2 * C + 3 * C * H)
        .map(|i| if i < 2 * C { sample() } else { sample() * 0.2 })
        .collect();
    let gpu = Gpu::new().unwrap();
    let d = &gpu.device;
    let state = Workspace::new(d, N as u32, None);
    let w = init(d, "weights", bytemuck::cast_slice(&weights), Usage::STORAGE);
    let bounds = [BEGIN as u32, END as u32, 0, 0];
    let region = init(d, "region", bytemuck::cast_slice(&bounds), Usage::UNIFORM);
    let kernel = Kernel::new(
        d,
        "pair_transition",
        include_str!("../shaders/pairformer/pair_transition.wgsl"),
    );
    let views = [&state.pages[0].pair.buffer, &w, &region].map(Buffer::as_entire_buffer_binding);
    let op = kernel.bind(d, [2, 1, 1], &views);
    let stack = Pairformer {
        gpu: &gpu,
        state,
        layers: vec![vec![op]],
    };
    stack
        .state
        .upload(&gpu, &pair, &[0.; N * 384], &[1.; N * N], &[1.; N]);
    stack.enqueue(0..1);
    let [got, _] = stack.state.read(&gpu);
    assert_eq!(got.len(), pair.len());
    assert_eq!(got[..BEGIN * C], pair[..BEGIN * C]);
    assert_eq!(got[END * C..], pair[END * C..]);

    // Scalar, row-major reference independent of the WGSL packing.
    let (scale, rest) = weights.split_at(C);
    let (bias, rest) = rest.split_at(C);
    let (up, down) = rest.split_at(C * 2 * H);
    for row in BEGIN..END {
        let x = &pair[row * C..(row + 1) * C];
        let mean = x.iter().sum::<f32>() / C as f32;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / C as f32;
        let norm: [f32; C] =
            std::array::from_fn(|i| (x[i] - mean) / (var + 1e-5).sqrt() * scale[i] + bias[i]);
        let project = |j| (0..C).map(|i| norm[i] * up[i * 2 * H + j]).sum::<f32>();
        let hidden: [f32; H] = std::array::from_fn(|j| {
            let gate = project(j);
            gate / (1.0 + (-gate).exp()) * project(H + j)
        });
        for col in 0..C {
            let expected = x[col] + (0..H).map(|j| hidden[j] * down[j * C + col]).sum::<f32>();
            let actual = got[row * C + col];
            assert!(
                (actual - expected).abs() < 2e-5,
                "row {row} col {col}: {actual} vs {expected}"
            );
        }
    }
}
