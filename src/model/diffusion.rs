//! The pair conditioning and attention biases are fixed for a sample. Build
//! their GPU buffers once and replay the same denoiser for every noise level.
use super::{Normal, atom::AtomEncoder, execution::*, features::Features, trunk::State};
use crate::{
    task::{Event, Progress},
    weights,
};
use std::io;
use wgpu::Buffer;

// This page also holds one expanded layer during replay.
const PAGE_ROWS: u32 = 65_536;
const LAYERS: usize = 24;

fn condition_pair(
    m: &Model<'_>,
    f: &Features,
    state: &State,
    page: &Buffer,
) -> (AtomEncoder, Vec<Buffer>) {
    let pairs = m.n * m.n;
    let norm = m.weights.pack("pair_norm", 0);
    let proj = m.weights.pack("pair_projection", 0);
    // Fold the unselected relative-position channels into the projection.
    let mut sums = [0f32; 256];
    for i in 128..267 {
        for j in 0..128 {
            sums[j] = (sums[j] as f64 + norm[i] as f64 * proj[i * 128 + j] as f64) as f32;
        }
    }
    let ids = m.upload(&f.ids);
    let norm = m.upload(&norm);
    let proj = m.upload(&proj);
    let sums = m.upload(&sums);
    let updates = ["pair_update0", "pair_update1"].map(|s| m.weight(s, 0));
    let atom = m.weight("encoder_pair", 0);
    let projected = m.alloc(pairs * 16);
    let logits: Vec<_> = (0..LAYERS).map(|_| m.alloc(pairs * 16)).collect();
    let scale = m.weight("pair_logits_norm", 0);
    let weights = m.weights.pack("pair_logits", 0);
    let groups: Vec<_> = weights
        .as_chunks::<{ 128 * 16 * 4 }>()
        .0
        .iter()
        .map(|w| m.upload(w))
        .collect();
    assert_eq!(groups.len() * 4, LAYERS);
    // Each chunk has all of its consumers queued before the next overwrite.
    // The projected atom pairs and per-head logits retain global indexing.
    for start in (0..pairs).step_by(PAGE_ROWS as usize) {
        let count = (pairs - start).min(PAGE_ROWS);
        let range = m.params(&[start, start + count, 128, 0]);
        let local = m.params(&[0, count, 0, 0]);
        let rows = linear(count.div_ceil(64));
        let mut plan = Plan::new();
        op!(
            m,
            plan,
            [pair_storage] condition::pair,
            rows,
            state.pair[0], state.pair[1],
            ids,
            norm,
            proj,
            sums,
            page,
            range
        );
        for update in &updates {
            op!(
                m,
                plan,
                condition::pair_update,
                linear(count),
                page,
                update,
                local
            );
        }
        op!(m, plan, atom::pair, rows, page, atom, projected, range);
        for (w, out) in groups.iter().zip(logits.as_chunks::<4>().0) {
            op!(
                m,
                plan,
                diff::logits,
                rows,
                page,
                scale,
                w,
                out[0],
                out[1],
                out[2],
                out[3],
                range
            );
        }
        m.run(&plan);
    }
    (
        AtomEncoder::prepare(m, f, &state.single, projected, atom, false),
        logits,
    )
}

fn layers(m: &Model<'_>, page: &Buffer) -> io::Result<Plan> {
    let unpack = weights::unpack_kernel(m.gpu);
    let mut upload = weights::Upload::default();
    let mut layers = Plan::new();
    for layer in 0..LAYERS {
        let count = m.weights.transformer(layer, &mut upload)?;
        assert!(u64::from(count) * 4 <= page.size());
        layers.push(upload.dispatch(m.gpu, &unpack, page));
        if (layer + 1) % 4 == 0 {
            m.gpu.finish_upload();
        }
    }
    Ok(layers)
}

fn transformer(
    m: &Model<'_>,
    plan: &mut Plan,
    cond: &Buffer,
    act: &Buffer,
    w: &Buffer,
    logits: Vec<Buffer>,
    layers: Plan,
) -> Buffer {
    let n = m.n;
    let norm = m.alloc(n * 384);
    op!(m, plan, diff::norm, linear(n), cond, norm);
    let [x, q, k, v, gate] = std::array::from_fn(|_| m.alloc(n * 768));
    let gathered = &x;
    // Attention probabilities and the feed-forward expansion are disjoint.
    let wide = m.alloc((n * 1536).max(4 * n.div_ceil(4) * 4 * (n + 1)));
    let heads = [0u32, 4, 8, 12].map(|i| m.params(&[i]));
    let tiles = n.div_ceil(4);
    let groups = n.div_ceil(32);
    // Input width and the three FP32 offsets for output, adaptive scale and bias.
    let output = m.params(&[768, 2_951_040, 3_540_864, 3_835_776]);
    let down = m.params(&[1536, 6_786_816, 7_966_464, 8_261_376]);
    // Each dispatch expands into the same page. Its last reader is the
    // feed-forward residual, before the next layer in this command buffer.
    for (unpack, bias) in layers.into_iter().zip(logits) {
        plan.push(unpack);
        op!(m, plan, diff::adaln, linear(tiles), act, norm, w, x);
        op!(m, plan, [diff::tile] diff::qkvg, [groups, 24, 4], x, w, q, k, v, gate);
        for head in &heads {
            op!(m, plan, diff::attend, [tiles, 4, 1], q, k, head, bias, wide);
            op!(
                m,
                plan,
                diff::gather,
                [groups, 4, 1],
                v,
                wide,
                head,
                gathered
            );
        }
        op!(m, plan, [diff::tile] diff::output, [groups, 24, 1], gathered, w, cond, act, output, gate);
        op!(m, plan, diff::ffnorm, linear(tiles), norm, w, act, x);
        op!(m, plan, [diff::tile] diff::wide, [groups, 48, 1], x, w, wide);
        op!(m, plan, [diff::tile] diff::output, [groups, 24, 1], wide, w, cond, act, down, gate);
    }
    op!(
        m,
        plan,
        diff::final,
        linear(n),
        act,
        m.weight("output_norm", 0),
        x
    );
    x
}

struct Denoiser {
    plan: Plan,
    noise: Buffer,
    positions: Buffer,
    update: Buffer,
    fourier: Vec<f32>,
}

impl Denoiser {
    fn new(m: &Model<'_>, f: &Features, state: &State, target: &Buffer) -> io::Result<Self> {
        let n = m.n;
        let mut plan = Plan::new();
        let cond = m.alloc(n * 384);
        let page = m.alloc(PAGE_ROWS * 128);
        let unpack = layers(m, &page)?;
        let (encoder, logits) = condition_pair(m, f, state, &page);
        let noise = m.alloc(256);
        let positions = m.alloc(n * 24 * 3);
        op!(
            m,
            plan,
            condition::single,
            linear(n),
            state.single,
            target,
            m.weight("single_norm", 0),
            m.weight("single_projection", 0),
            noise,
            m.weight("noise_projection", 0),
            cond
        );
        for name in ["single_update0", "single_update1"] {
            op!(
                m,
                plan,
                condition::single_update,
                linear(n.div_ceil(4)),
                cond,
                m.weight(name, 0)
            );
        }
        let encoded = encoder.encode(m, &mut plan, &positions, false);
        let act = m.alloc(n * 768);
        op!(
            m,
            plan,
            diff::embed,
            linear(n),
            cond,
            m.weight("embedding_norm", 0),
            m.weight("embedding_projection", 0),
            act,
            encoded
        );
        let tokens = transformer(m, &mut plan, &cond, &act, &page, logits, unpack);
        let update = encoder.decode(m, &mut plan, &tokens);
        Ok(Self {
            plan,
            noise,
            positions,
            update,
            fourier: m.weights.pack("fourier", 0),
        })
    }

    fn evaluate(&self, m: &Model<'_>, t: f64, input: &[f32]) -> Vec<f32> {
        let time = (t / 16.).ln() / 4.;
        let noise: [f32; 256] = std::array::from_fn(|i| {
            (std::f64::consts::TAU * (self.fourier[i] as f64 * time + self.fourier[i + 256] as f64))
                .cos() as f32
        });
        m.write(&self.noise, &noise);
        m.write(&self.positions, input);
        m.run(&self.plan);
        m.read(&self.update)
    }
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let scale = 1. / v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-10);
    v.map(|x| x * scale)
}

fn augment(f: &Features, random: &mut Normal, xyz: &mut [f32]) {
    let mut centre = [0.; 3];
    for a in &f.atoms {
        for (sum, &v) in centre.iter_mut().zip(&xyz[a.slot * 3..a.slot * 3 + 3]) {
            *sum += v as f64
        }
    }
    let centre = centre.map(|s| s / (f.atoms.len() as f64 + 1e-6));
    let u = unit(random.vector());
    let v = random.vector();
    let dot = u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
    let v = unit(std::array::from_fn(|i| v[i] - dot * u[i]));
    let w = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let shift = random.vector();
    for (pos, &mask) in xyz.as_chunks_mut::<3>().0.iter_mut().zip(&f.mask) {
        let [x, y, z] = std::array::from_fn(|i| pos[i] as f64 - centre[i]);
        for i in 0..3 {
            pos[i] = (x * u[i] + y * v[i] + z * w[i] + shift[i]) as f32 * mask;
        }
    }
}

fn sigma(i: u32, steps: u32) -> f64 {
    // foldBatch selects the geometric schedule and exponential update.
    let high = 160f64.ln();
    let low = 0.0004f64.ln();
    16. * (high + (i as f64 / steps as f64) * (low - high)).exp()
}

pub fn sample(
    m: &Model<'_>,
    f: &Features,
    state: &State,
    target: &Buffer,
    steps: u32,
    seed: u32,
    progress: &Progress,
) -> io::Result<Vec<f32>> {
    progress.report(Event::Diffusion { step: 0, steps })?;
    let denoiser = Denoiser::new(m, f, state, target)?;
    progress.check()?;
    let mut random = Normal(seed);
    let mut prev = sigma(0, steps);
    let mut xyz: Vec<f32> = (0..f.mask.len() * 3)
        .map(|_| (random.next() * prev) as f32)
        .collect();
    let mut input = vec![0.; xyz.len()];
    for step in 1..=steps {
        augment(f, &mut random, &mut xyz);
        let level = sigma(step, steps);
        let t = prev * if level > 1. { 1.8 } else { 1. };
        let injection = 1.003 * (t * t - prev * prev).max(0.).sqrt();
        let denom = t * t + 256.;
        for (i, p) in xyz.iter_mut().enumerate() {
            *p = (*p as f64 + injection * random.next()) as f32;
            input[i] = ((*p * f.mask[i / 3]) as f64 / denom.sqrt()) as f32;
        }
        let update = denoiser.evaluate(m, t, &input);
        let keep = (level / t).powf(1.5);
        for (i, pos) in xyz.iter_mut().enumerate() {
            let noisy = *pos as f64;
            let clean = (256. / denom * noisy + 16. * t / denom.sqrt() * update[i] as f64) as f32
                * f.mask[i / 3];
            *pos = (keep * noisy + (1. - keep) * clean as f64) as f32;
        }
        progress.report(Event::Diffusion { step, steps })?;
        prev = level;
    }
    Ok(xyz)
}

#[test]
fn noise_schedule_decreases() {
    assert!((sigma(100, 200) - 16. * (160. * 0.0004f64).sqrt()).abs() < 1e-9);
    assert!((sigma(0, 200) - 2560.).abs() < 1e-9);
    assert!((sigma(200, 200) - 0.0064).abs() < 1e-9);
    assert!((1..=200).all(|i| sigma(i, 200) < sigma(i - 1, 200)));
}

#[test]
#[ignore = "requires a wgpu compute adapter"]
fn gpu_attention_includes_keys_past_the_first_1024() {
    use crate::gpu::{Gpu, Kernel, buffer, init};
    use wgpu::BufferUsages as Usage;

    let gpu = Gpu::new().unwrap();
    let d = &gpu.device;
    // One head, four queries. The last key has twice the weight of each
    // earlier key. This checks the maximum, numerator and denominator.
    for n in [1024_usize, 1025, 2049, 4095] {
        let shader = model_shader!(diff::attend).replace("__N__", &n.to_string());
        let kernel = Kernel::new(d, "diff_attend", &shader);
        let mut bias = vec![0f32; n * 4];
        for row in bias.chunks_exact_mut(n) {
            row[n - 1] = std::f32::consts::LN_2;
        }
        let q = buffer(d, "q", 4 * 768 * 4, Usage::STORAGE, false);
        let k = buffer(d, "k", n as u64 * 48 * 4, Usage::STORAGE, false);
        let head = init(d, "head", &[0; 4], Usage::UNIFORM);
        let bias = init(d, "bias", bytemuck::cast_slice(&bias), Usage::STORAGE);
        let scores = buffer(
            d,
            "scores",
            (n + 1) as u64 * 16,
            Usage::STORAGE | Usage::COPY_SRC,
            false,
        );
        let views = [&q, &k, &head, &bias, &scores].map(Buffer::as_entire_buffer_binding);
        let op = kernel.bind(d, [1, 1, 1], &views);
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            op.encode(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);
        let got = readback(&gpu, &scores);
        assert!(got[..4 * (n - 1)].iter().all(|v| (v - 0.5).abs() < 1e-6));
        assert_eq!(&got[4 * (n - 1)..4 * n], &[1.; 4]);
        let total = (n + 1) as f32 * 0.5;
        assert!(got[4 * n..].iter().all(|v| (v - total).abs() < 1e-3));
    }
}
