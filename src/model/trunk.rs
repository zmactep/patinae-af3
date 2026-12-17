//! Sequence embedding, empty templates, MSA and recycling.
use super::{execution::*, features::Features, msa::CHANNELS};
use crate::{
    pairformer::{Pairformer, Workspace, pair_split},
    task::{Event, Progress},
};
use std::io;
use wgpu::Buffer;

pub struct State {
    pub pair: [Buffer; 2],
    pub single: Buffer,
}

impl State {
    fn new(m: &Model<'_>) -> Self {
        let split = pair_split(m.n);
        Self {
            // A short sequence uses one page and an unused second binding.
            pair: [split, m.n - split].map(|rows| m.alloc((rows * m.n * 128).max(4))),
            single: m.alloc(m.n * 384),
        }
    }
    pub(super) fn workspace(&self, m: &Model<'_>) -> Workspace {
        let work = Workspace::new(&m.gpu.device, m.n, Some((&self.pair, &self.single)));
        m.write(&work.pair_mask, &vec![1.; (m.n * m.n) as usize]);
        m.write(&work.sequence_mask, &vec![1.; m.n as usize]);
        work
    }
}

// MSA executes only the pair path. Confidence also updates the single
// representation, using exactly the layout of the 48 trunk layers.
pub(super) fn block(m: &Model<'_>, work: &Workspace, plan: &mut Plan, stage: &str, layer: usize) {
    let pack = |suffix: &str| m.weight(&format!("{stage}_{suffix}"), layer);
    let pair = ["out", "in", "grid1", "grid2", "transition"].map(pack);
    let single =
        (stage == "confidence").then(|| ["logits", "single", "single_transition"].map(pack));
    plan.extend(
        work.bind(
            &m.gpu.device,
            &m.pair_kernels,
            &m.sequential_attention,
            pair.each_ref().map(Buffer::as_entire_buffer_binding),
            single
                .as_ref()
                .map(|parts| parts.each_ref().map(Buffer::as_entire_buffer_binding)),
        ),
    );
}

fn template(m: &Model<'_>, pair: &[Buffer; 2], work: &Workspace) {
    let n = m.n;
    let p = n * n;
    let mut plan = Plan::new();
    let w = m.weight("template", 0);
    let act = m.alloc(p * 64);
    let [norm, a, b, hidden] = work.track_buffers();
    let gate = m.alloc(p * 64);
    let tile = linear(p.div_ceil(8));
    let range = m.params(&[0, p, 0, 0]);
    let [y, z, _] = linear(p.div_ceil(64));
    // Four identical missing templates are reduced by multiplicity.
    op!(
        m,
        plan,
        [pair_storage] template::embed,
        linear(p.div_ceil(4)),
        pair[0], pair[1],
        m.alloc(m.n),
        w,
        act,
        m.alloc(p * 6)
    );
    let mask = &work.pair_mask;
    let bias = &work.bias;
    for layer in 0..2 {
        let weights = |suffix: &str| m.weight(&format!("template_{suffix}"), layer);
        let pair = &act;
        let contract = [n.div_ceil(32), n.div_ceil(32), 64];
        for direction in ["out", "in"] {
            let w = weights(direction);
            op!(m, plan, template::tri_norm, tile, pair, w, norm);
            op!(m, plan, template::tri_input, [2, y, z], norm, mask, w, a, b);
            if direction == "out" {
                op!(m, plan, template::tri_outgoing, contract, a, b, hidden)
            } else {
                op!(m, plan, template::tri_incoming, contract, a, b, hidden)
            }
            op!(m, plan, template::tri_hidden, tile, hidden, w, a);
            op!(m, plan, template::tri_output, [1, y, z], norm, a, w, pair);
        }
        let grid = [n.div_ceil(64), n, 4];
        for axis in ["grid1", "grid2"] {
            let w = weights(axis);
            op!(m, plan, template::grid_norm, tile, pair, w, norm);
            op!(
                m,
                plan,
                template::grid_bias,
                linear(p.div_ceil(64)),
                norm,
                w,
                bias
            );
            if axis == "grid1" {
                op!(
                    m,
                    plan,
                    template::grid_project,
                    tile,
                    norm,
                    w,
                    a,
                    b,
                    hidden,
                    gate
                );
                op!(
                    m,
                    plan,
                    template::grid_attend,
                    grid,
                    a,
                    b,
                    hidden,
                    bias,
                    mask,
                    norm
                );
                op!(m, plan, template::grid_output, tile, norm, gate, w, pair);
            } else {
                op!(
                    m,
                    plan,
                    template::grid_project_t,
                    tile,
                    norm,
                    w,
                    a,
                    b,
                    hidden,
                    gate
                );
                op!(
                    m,
                    plan,
                    template::grid_attend_t,
                    grid,
                    a,
                    b,
                    hidden,
                    bias,
                    mask,
                    norm
                );
                op!(m, plan, template::grid_output_t, tile, norm, gate, w, pair);
            }
        }
        op!(
            m,
            plan,
            template::transition,
            linear(p),
            pair,
            weights("transition"),
            range
        );
    }

    op!(
        m,
        plan,
        template::accumulate,
        linear(p.div_ceil(64)),
        act,
        w,
        norm,
        m.upload(&[4f32])
    );
    op!(
        m,
        plan,
        [pair_storage] template::output,
        linear(p.div_ceil(4)),
        pair[0], pair[1],
        norm,
        w
    );
    m.run(&plan);
}

fn msa_stack(m: &Model<'_>, pair: &[Buffer; 2], msa: &Buffer, work: &Workspace) {
    let n = m.n;
    let p = n * n;
    let rows_msa = n * m.depth;

    let mask = m.upload(&vec![1f32; rows_msa as usize]);
    let [values, left, logits, right] = work.track_buffers();
    // A deep alignment can exceed the pair workspace on short chains.
    let scratch = |buffer: &Buffer, floats: u32| {
        if buffer.size() >= u64::from(floats) * size_of::<f32>() as u64 {
            buffer.clone()
        } else {
            m.alloc(floats)
        }
    };
    let [values, left, right] = [values, left, right].map(|b| scratch(b, rows_msa * CHANNELS));
    let keys = m.alloc(n);
    let count = m.alloc(p);
    // Bound the 32 x 32 outer product temporary to 64 MiB.
    let rows = n.min(16384 / n);
    let outer = scratch(&values, rows * n * 1024);
    for layer in 0..4 {
        let mut plan = Plan::new();
        let opm = m.weight("msa_opm", layer);
        let att = m.weight("msa_attention", layer);
        let update = m.weight("msa_update", layer);
        op!(
            m,
            plan,
            msa::normalize,
            linear(rows_msa.div_ceil(4)),
            msa,
            mask,
            opm,
            left,
            right
        );
        op!(
            m,
            plan,
            msa::denominator,
            linear(p.div_ceil(64)),
            mask,
            count
        );
        // The vectorized projection writes one slab at a time. Counts and
        // MSA inputs retain global indexing even for the second slab.
        let split = pair_split(n);
        for (output, span) in pair.iter().zip([0..split, split..n]) {
            for start in span.clone().step_by(rows as usize) {
                let height = rows.min(span.end - start);
                let contract = m.params(&[height * 32, m.depth, n * 32, start * 32, 0, 0, n, 0]);
                let project = m.params(&[
                    height * n,
                    1024,
                    128,
                    4224,
                    135296,
                    0,
                    start * n,
                    (start - span.start) * n,
                ]);
                op!(
                    m,
                    plan,
                    outer::product,
                    [n.div_ceil(4), height.div_ceil(4), 1],
                    left,
                    right,
                    contract,
                    outer
                );
                op!(
                    m,
                    plan,
                    outer::project,
                    [1, (height * n).div_ceil(64), 1],
                    outer,
                    opm,
                    project,
                    output,
                    count
                );
            }
        }
        op!(m, plan, msa::keys, linear(n.div_ceil(64)), mask, keys);
        op!(
            m,
            plan,
            [pair_storage] msa::logits,
            linear(p.div_ceil(64)),
            pair[0], pair[1],
            keys,
            att,
            logits
        );
        op!(m, plan, msa::softmax, linear(n * 8), logits);
        op!(
            m,
            plan,
            msa::project,
            linear(rows_msa.div_ceil(16)),
            msa,
            att,
            values,
            left
        );
        op!(
            m,
            plan,
            msa::average,
            linear(n.div_ceil(8) * m.depth),
            logits,
            values,
            left,
            att,
            right
        );
        op!(m, plan, residual, linear(rows_msa), msa, right);
        op!(
            m,
            plan,
            msa::transition,
            linear(rows_msa),
            msa,
            update,
            values
        );
        op!(m, plan, residual, linear(rows_msa), msa, values);
        block(m, work, &mut plan, "msa", layer);
        m.run(&plan);
    }
}

fn embed(
    m: &Model<'_>,
    f: &Features,
    target: &Buffer,
    state: &State,
    seed: u32,
    pass: u32,
) -> Buffer {
    let n = m.n;
    let p = n * n;

    let w = m.weight("embed", 0);
    let left = m.alloc(n * 128);
    let right = m.alloc(n * 128);
    let msa_target = m.alloc(n * CHANNELS);
    // Stock AF3 uses the directed CCD edges. Do not mirror this matrix.
    let bonds = if f.bonds.is_empty() {
        m.alloc(p)
    } else {
        let mut edges = vec![0f32; p as usize];
        for &(from, to, _) in &f.bonds {
            let i = f.atoms[from].slot / super::features::DENSE;
            let j = f.atoms[to].slot / super::features::DENSE;
            edges[i * n as usize + j] = 1.;
        }
        m.upload(&edges)
    };
    let msa = m.alloc(n * m.depth * CHANNELS);
    let (codes, deletions) = f.msa.draw(m.depth, seed, pass);
    let mut plan = Plan::new();
    op!(
        m,
        plan,
        embed::tokens,
        linear(n * 2),
        target,
        w,
        left,
        right,
        msa_target,
        target
    );
    op!(
        m,
        plan,
        [pair_storage] embed::pair,
        linear(p),
        state.pair[0], state.pair[1],
        left,
        right,
        m.upload(&f.ids),
        w,
        bonds,
        m.params(&[0, p, 0, 0])
    );
    op!(
        m,
        plan,
        embed::msa,
        linear((m.depth * n).div_ceil(64)),
        m.upload(&codes),
        m.upload(&deletions),
        msa_target,
        w,
        msa
    );
    op!(m, plan, embed::single, linear(n), target, w, state.single);
    m.run(&plan);
    msa
}

pub fn trunk(
    m: &Model<'_>,
    f: &Features,
    target: &Buffer,
    recycles: u32,
    seed: u32,
    progress: &Progress,
) -> io::Result<State> {
    let state = State::new(m);
    let stack = Pairformer::with_state(
        m.gpu,
        &m.weights.store,
        &m.pair_kernels,
        state.workspace(m),
        progress,
    )?;
    for pass in 0..=recycles {
        progress.report(Event::Trunk { pass: pass + 1 })?;
        let msa = embed(m, f, target, &state, seed, pass);
        progress.check()?;
        template(m, &state.pair, &stack.state);
        progress.check()?;
        msa_stack(m, &state.pair, &msa, &stack.state);
        progress.report(Event::Pairformer { pass: pass + 1 })?;
        stack.run(progress)?;
    }
    Ok(state)
}
