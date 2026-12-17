//! Score a single diffusion sample, consuming the final trunk activations.
use super::{
    execution::*,
    features::Features,
    trunk::{State, block},
};
use wgpu::Buffer;

pub fn scores(
    m: &Model<'_>,
    f: &Features,
    state: State,
    target: &Buffer,
    xyz: &[f32],
) -> (Vec<f32>, f64) {
    let n = m.n;
    let pairs = n * n;
    let work = state.workspace(m);
    let mask = &work.pair_mask;
    {
        let w = m.weight("confidence_embed", 0);
        let [left, right] = std::array::from_fn(|_| m.alloc(n * 128));
        let beta: Vec<_> = f
            .beta
            .iter()
            .flat_map(|i| xyz[i * 3..i * 3 + 3].iter().copied())
            .collect();
        let mut plan = Plan::new();
        op!(
            m,
            plan,
            confidence::project,
            linear(n),
            target,
            w,
            left,
            right
        );
        op!(
            m,
            plan,
            [pair_storage] confidence::embed,
            linear(pairs),
            state.pair[0], state.pair[1],
            left,
            m.upload(&beta),
            mask,
            w,
            right
        );
        m.run(&plan);
    }
    for layer in 0..4 {
        let mut plan = Plan::new();
        block(m, &work, &mut plan, "confidence", layer);
        m.run(&plan);
    }
    let mut plan = Plan::new();
    let w = m.weight("heads", 0);
    let tm = m.alloc(pairs);
    let plddt = m.alloc(n * 24);
    let d0 = 1.24 * f64::from(n.max(19) - 15).cbrt() - 1.8;
    let tm_weights: [f32; 64] = std::array::from_fn(|bin| {
        let centre = 0.25 + 0.5 * bin as f64;
        (1. / (1. + (centre / d0).powi(2))) as f32
    });
    op!(
        m,
        plan,
        [pair_storage] confidence::pair,
        linear(pairs),
        state.pair[0], state.pair[1],
        mask,
        w,
        m.alloc(pairs),
        m.alloc(pairs),
        tm,
        m.upload(&tm_weights)
    );
    op!(
        m,
        plan,
        confidence::atom,
        linear(n),
        state.single,
        w,
        plddt,
        m.alloc(n * 24 * 2)
    );
    m.run(&plan);
    let ptm = m
        .read(&tm)
        .chunks_exact(n as usize)
        .map(|row| row.iter().copied().map(f64::from).sum::<f64>() / n as f64)
        .fold(0., f64::max);
    (m.read(&plddt), ptm)
}
