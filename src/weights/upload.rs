//! Pack layer parameters and expand INT5 weights on the GPU.
//! The FP32 offsets match the portable WGSL kernels.
use super::{Store, TRUNK_PREFIX, Tensor};
use crate::{
    gpu::{Dispatch, Gpu, Kernel, buffer, init},
    pairformer::LAYERS,
    task::Progress,
};
use std::{io, num::NonZeroU64};
use wgpu::{Buffer, BufferBinding, BufferUsages as Usage};

#[derive(Clone, Copy)]
pub(crate) enum Part {
    Out,
    In,
    Grid1,
    Grid2,
    Pair,
    Logits,
    Single,
    Transition,
}
const PART_BYTES: [u64; 8] = [
    398336, 398336, 330752, 330752, 787456, 9216, 2953728, 7080960,
];
pub(crate) const BLOCK_BYTES: u64 = 12_289_536;
impl Part {
    fn offset(self) -> u64 {
        PART_BYTES[..self as usize].iter().sum()
    }
    fn size(self) -> u64 {
        PART_BYTES[self as usize]
    }
    pub(crate) fn view(self, b: &Buffer) -> BufferBinding<'_> {
        BufferBinding {
            buffer: b,
            offset: self.offset(),
            size: NonZeroU64::new(self.size()),
        }
    }
}

impl Tensor {
    fn count(&self) -> usize {
        assert_eq!(self.shape[0], LAYERS);
        self.shape[1..].iter().product()
    }
}

#[derive(Clone, Copy)]
enum Order {
    Flat,
    Transposed,
    Split(u32),
}
#[derive(Default)]
pub(crate) struct Upload {
    codes: Vec<u8>,
    scales: Vec<u8>,
    zeros: Vec<u8>,
    descriptors: Vec<[u32; 64]>,
    groups: u32,
}
struct Pack<'a> {
    store: &'a Store,
    layer: usize,
    part: Part,
    prefix: &'a str,
    upload: &'a mut Upload,
}
impl Pack<'_> {
    fn direct(&mut self, leaf: &str, dst: u32) -> io::Result<()> {
        let t = &self.store.layout.tensors[&format!("{TRUNK_PREFIX}{}{leaf}", self.prefix)];
        assert_eq!(t.dtype, "float32");
        assert!((dst as u64 + t.count() as u64) * 4 <= self.part.size());
        self.upload.flat(
            self.store,
            t,
            self.layer,
            t.count(),
            self.part.offset() as u32 / 4 + dst,
        )
    }
    fn norm(&mut self, path: &str, dst: u32, width: u32) -> io::Result<()> {
        self.direct(&format!("{path}/scale"), dst)?;
        self.direct(&format!("{path}/offset"), dst + width)
    }
    fn matrix(&mut self, leaf: &str, dst: u32, order: Order, stride: u32) -> io::Result<()> {
        let t = &self.store.layout.tensors[&format!("{TRUNK_PREFIX}{}{leaf}/weights", self.prefix)];
        assert!(t.dtype == "int5" && t.block == Some(32) && t.count().is_multiple_of(32));
        let up = &mut self.upload;
        let total = t.count() as u32;
        let (count, inner, step, outer, bias) = match order {
            Order::Flat => (total, total, 1, 0, 0),
            Order::Transposed => (total, 128, 128, 1, 0),
            Order::Split(side) => (total / 2, 128, 256, 2, side),
        };
        assert!(u64::from(dst + (count - 1) * stride) * 4 < self.part.size());
        // Params is the 256-byte record defined in unpack.wgsl. Source bases
        // are bytes for codes and half elements for scales / zero points.
        up.record(
            count,
            self.part.offset() as u32 / 4 + dst,
            [1, inner, step, outer, stride, 1],
            bias,
        );
        up.quantized(self.store, t, self.layer, t.count())
    }
    fn fill(&mut self) -> io::Result<()> {
        use Order::*;
        use Part::*;
        match self.part {
            Out | In => {
                self.norm("left_norm_input", 0, 128)?;
                self.norm("center_norm", 66304, 128)?;
                for side in 0..2 {
                    self.matrix("projection", 256 + side * 33024, Split(side), 1)?;
                    self.matrix("gate", 16768 + side * 33024, Split(side), 1)?;
                }
                self.matrix("output_projection", 66560, Transposed, 1)?;
                self.matrix("gating_linear", 83072, Transposed, 1)
            }
            Grid1 | Grid2 => {
                self.norm("act_norm", 0, 128)?;
                self.matrix("pair_bias_projection", 256, Flat, 1)?;
                for (i, (leaf, order)) in [
                    ("q_projection", Transposed),
                    ("k_projection", Transposed),
                    ("v_projection", Flat),
                    ("gating_query", Transposed),
                ]
                .into_iter()
                .enumerate()
                {
                    self.matrix(leaf, 768 + i as u32, order, 4)?;
                }
                self.matrix("output_projection", 66304, Flat, 1)
            }
            Pair | Transition => {
                let c = if matches!(self.part, Pair) { 128 } else { 384 };
                self.norm("input_layer_norm", 0, c)?;
                self.matrix("transition1", 2 * c, Flat, 1)?;
                self.matrix("transition2", 2 * c + 8 * c * c, Flat, 1)
            }
            Logits => {
                self.norm("single_pair_logits_norm", 0, 128)?;
                self.matrix("single_pair_logits_projection", 256, Flat, 1)
            }
            Single => {
                self.norm("layer_norm", 0, 384)?;
                self.direct("q_projection/bias", 148224)?;
                self.matrix("q_projection", 768, Flat, 1)?;
                for (i, leaf) in [
                    "k_projection",
                    "v_projection",
                    "gating_query",
                    "transition2",
                ]
                .into_iter()
                .enumerate()
                {
                    self.matrix(leaf, 148608 + i as u32 * 384 * 384, Flat, 1)?;
                }
                Ok(())
            }
        }
    }
}
impl Upload {
    pub(super) fn clear(&mut self) {
        self.codes.clear();
        self.scales.clear();
        self.zeros.clear();
        self.descriptors.clear();
        self.groups = 0;
    }

    pub(super) fn flat(
        &mut self,
        store: &Store,
        t: &Tensor,
        layer: usize,
        count: usize,
        dst: u32,
    ) -> io::Result<()> {
        self.record(
            count as u32,
            dst,
            [u32::from(t.block.is_some()), count as u32, 1, 0, 1, 1],
            0,
        );
        if t.block.is_some() {
            self.quantized(store, t, layer, count)
        } else {
            store.read(t, layer, t.byte_offset, count * 4, &mut self.codes)
        }
    }

    fn quantized(
        &mut self,
        store: &Store,
        t: &Tensor,
        layer: usize,
        count: usize,
    ) -> io::Result<()> {
        assert!(count.is_multiple_of(32));
        let groups = count / 32;
        store.read(t, layer, t.byte_offset, groups * 20, &mut self.codes)?;
        store.read(
            t,
            layer,
            t.scale_offset.unwrap(),
            groups * 2,
            &mut self.scales,
        )?;
        store.read(
            t,
            layer,
            t.zero_offset.unwrap(),
            groups * 2,
            &mut self.zeros,
        )
    }

    // Layout shared by the trunk loader and the denoiser's flat INT5 tensors.
    fn record(&mut self, count: u32, dst: u32, layout: [u32; 6], bias: u32) {
        let mut row = [0; 64];
        row[0] = self.codes.len() as u32;
        row[4] = (self.scales.len() / 2) as u32;
        row[8] = bias;
        row[16] = count;
        row[17] = dst;
        row[18..24].copy_from_slice(&layout);
        row[24] = self.groups;
        self.groups += count.div_ceil(512);
        self.descriptors.push(row);
    }

    pub(crate) fn dispatch(&mut self, g: &Gpu, kernel: &Kernel, w: &Buffer) -> Dispatch {
        self.descriptors[0][25] = self.groups;
        let codes = init(&g.device, "codes", &self.codes, Usage::STORAGE);
        let scales = init(&g.device, "scales", &self.scales, Usage::STORAGE);
        let zeros = init(&g.device, "zeros", &self.zeros, Usage::STORAGE);
        let table = init(
            &g.device,
            "unpack table",
            bytemuck::cast_slice(&self.descriptors),
            Usage::STORAGE,
        );
        kernel.bind(
            &g.device,
            [self.groups, 1, 1],
            &[&codes, &scales, &zeros, w, &table].map(Buffer::as_entire_buffer_binding),
        )
    }

    fn build(store: &Store, layer: usize) -> io::Result<Self> {
        use Part::*;
        let mut upload = Self::default();
        for (part, prefix) in [
            (Out, "triangle_multiplication_outgoing/"),
            (In, "triangle_multiplication_incoming/"),
            (Grid1, "pair_attention1/"),
            (Grid2, "pair_attention2/"),
            (Pair, "pair_transition/"),
            (Logits, ""),
            (Single, "single_attention_"),
            (Transition, "single_transition/"),
        ] {
            Pack {
                store,
                layer,
                part,
                prefix,
                upload: &mut upload,
            }
            .fill()?;
        }
        Ok(upload)
    }
}

pub(crate) fn unpack_kernel(g: &Gpu) -> Kernel {
    Kernel::new(
        &g.device,
        "unpack",
        include_str!("../shaders/weights/unpack.wgsl"),
    )
}

pub(crate) fn load(g: &Gpu, store: &Store, progress: &Progress) -> io::Result<Vec<Buffer>> {
    let kernel = unpack_kernel(g);
    let mut weights = Vec::with_capacity(LAYERS);
    for layer in 0..LAYERS {
        progress.check()?;
        let mut up = Upload::build(store, layer)?;
        let w = buffer(&g.device, "layer", BLOCK_BYTES, Usage::STORAGE, false);
        let op = up.dispatch(g, &kernel, &w);
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            op.encode(&mut pass);
        }
        g.queue.submit([enc.finish()]);
        if (layer + 1) % 4 == 0 {
            g.wait();
        }
        weights.push(w);
    }
    g.wait();
    Ok(weights)
}
#[test]
fn weight_regions_are_aligned() {
    assert!(PART_BYTES.iter().all(|n| n % 256 == 0));
    assert_eq!(PART_BYTES.iter().sum::<u64>(), BLOCK_BYTES);
}
