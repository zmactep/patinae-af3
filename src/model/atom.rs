//! Atom-to-token attention shared by the target embedding and the diffusion head.
use super::{execution::*, features::Features};
use wgpu::Buffer;

pub struct AtomEncoder {
    gather: Buffer,
    mask: Buffer,
    condition: Buffer,
    query_mask: Buffer,
    key_mask: Buffer,
    weights: Buffer,
    logits: Buffer,
    decoder: Option<(Buffer, Buffer)>,
    projections: [Buffer; 4],
    key_values: [Buffer; 2],
    activation: Buffer,
}

impl AtomEncoder {
    pub fn prepare(
        m: &Model<'_>,
        features: &Features,
        single: &Buffer,
        pair_proj: Buffer,
        weights: Buffer,
        target: bool,
    ) -> Self {
        let (gathers, qref, kref) = features.gathers();
        let gather = m.upload(&gathers);
        let mask = m.upload(&features.mask);
        let prefix = if target { "target" } else { "encoder" };
        let atom =
            m.upload(&features.condition(&m.weights.pack(&format!("{prefix}_reference"), 0)));
        let n = m.n;
        let q = m.q;
        let kr = q / 32 * m.k;
        let single_proj = m.alloc(n * 128);
        let condition = m.alloc(q * 128);
        let query_mask = m.alloc(q);
        let key_cond = m.alloc(kr * 128);
        let key_mask = m.alloc(kr);
        let geometry = m.alloc(q * m.k * 16);
        let logits = m.alloc(q * m.k * 12);
        let mut plan = Plan::new();
        op!(
            m,
            plan,
            atom::single,
            linear(n.div_ceil(64)),
            single,
            weights,
            single_proj
        );
        op!(
            m,
            plan,
            atom::queries,
            linear(q * 2),
            atom,
            mask,
            gather,
            single_proj,
            condition,
            query_mask
        );
        op!(
            m,
            plan,
            atom::keys,
            linear(kr * 2),
            condition,
            query_mask,
            gather,
            key_cond,
            key_mask
        );
        let rows = linear((q * m.k).div_ceil(64));
        op!(
            m,
            plan,
            atom::geometry,
            rows,
            condition,
            key_cond,
            m.upload(&qref),
            m.upload(&kref),
            gather,
            pair_proj,
            weights,
            geometry
        );
        op!(m, plan, atom::logits, rows, geometry, weights, logits);
        // Geometry and both sets of biases are independent of the noise level.
        // Consume geometry here instead of retaining it in the replay plan.
        let decoder = (!target).then(|| {
            let w = m.weight("decoder_pair", 0);
            let bias = m.alloc(q * m.k * 12);
            op!(m, plan, decoder::logits, rows, geometry, w, bias);
            (w, bias)
        });
        m.run(&plan);
        Self {
            gather,
            mask,
            condition,
            query_mask,
            key_mask,
            weights,
            logits,
            decoder,
            projections: std::array::from_fn(|_| m.alloc(q * 128)),
            key_values: [key_cond, m.alloc(kr * 128)],
            activation: m.alloc(q * 128),
        }
    }

    fn blocks(&self, m: &Model<'_>, plan: &mut Plan, name: &str, act: &Buffer, logits: &Buffer) {
        let q = m.q;
        let kr = q / 32 * m.k;
        let [queries, k0, v0, gate] = &self.projections;
        let [keys, values] = &self.key_values;
        for layer in 0..3 {
            let w = m.weight(name, layer);
            op!(
                m,
                plan,
                atom::project,
                linear(q / 4),
                act,
                self.condition,
                w,
                queries,
                gate
            );
            op!(
                m,
                plan,
                atom::kv,
                linear(q / 4),
                act,
                self.condition,
                w,
                k0,
                v0
            );
            op!(
                m,
                plan,
                atom::expand,
                linear(kr * 2),
                k0,
                v0,
                self.gather,
                keys,
                values
            );
            let block = q * m.k * 4;
            plan.push(m.call(
                "atom_attend",
                model_shader!(atom::attend),
                linear(q * 4),
                &[
                    queries.as_entire_buffer_binding(),
                    keys.as_entire_buffer_binding(),
                    values.as_entire_buffer_binding(),
                    window(logits, block * layer as u32, block),
                    self.query_mask.as_entire_buffer_binding(),
                    self.key_mask.as_entire_buffer_binding(),
                    k0.as_entire_buffer_binding(),
                ],
            ));
            op!(
                m,
                plan,
                atom::output,
                linear(q / 4),
                k0,
                gate,
                self.condition,
                w,
                act
            );
        }
    }

    pub fn encode(
        &self,
        m: &Model<'_>,
        plan: &mut Plan,
        positions: &Buffer,
        target: bool,
    ) -> Buffer {
        let act = &self.activation;
        op!(
            m,
            plan,
            atom::activation,
            linear(m.q * 2),
            self.condition,
            self.query_mask,
            positions,
            self.gather,
            self.weights,
            act
        );
        self.blocks(
            m,
            plan,
            if target {
                "target_blocks"
            } else {
                "encoder_blocks"
            },
            act,
            &self.logits,
        );
        op!(m, plan, atom::mask, linear(m.q * 2), self.query_mask, act);
        if target {
            let out = m.alloc(m.n * 384);
            op!(
                m,
                plan,
                atom::target,
                linear(m.n * 6),
                act,
                self.query_mask,
                self.gather,
                self.mask,
                self.weights,
                out
            );
            out
        } else {
            let out = m.alloc(m.n * 768);
            op!(
                m,
                plan,
                atom::aggregate,
                linear(m.n * 12),
                act,
                self.query_mask,
                self.gather,
                self.mask,
                self.weights,
                out
            );
            out
        }
    }
    pub fn decode(&self, m: &Model<'_>, plan: &mut Plan, tokens: &Buffer) -> Buffer {
        let (weights, logits) = self.decoder.as_ref().expect("diffusion decoder");
        let act = m.alloc(m.q * 128);
        let out = m.alloc(m.n * 24 * 3);
        op!(
            m,
            plan,
            decoder::input,
            linear(m.q),
            tokens,
            self.activation,
            self.query_mask,
            self.gather,
            weights,
            act
        );
        self.blocks(m, plan, "decoder_blocks", &act, logits);
        op!(
            m,
            plan,
            decoder::output,
            linear((m.n * 24).div_ceil(64)),
            act,
            self.query_mask,
            self.gather,
            weights,
            out
        );
        out
    }
}

pub fn target(m: &Model<'_>, f: &Features) -> Buffer {
    let weights = m.weight("target_pair", 0);
    let proj = m.alloc(m.n * m.n * 16);
    let mut init = Plan::new();
    // Every input pair is zero before the first embedding, including the
    // affine offset of the normalizer. Broadcast one identical input row.
    op!(
        m,
        init,
        atom::pair,
        linear((m.n * m.n).div_ceil(64)),
        m.alloc(128),
        weights,
        proj,
        m.params(&[0, m.n * m.n, 0, 0])
    );
    m.run(&init);
    let encoder = AtomEncoder::prepare(m, f, &m.alloc(m.n * 384), proj, weights, true);
    let mut plan = Plan::new();
    let result = encoder.encode(m, &mut plan, &m.alloc(m.n * 24 * 3), true);
    m.run(&plan);
    m.upload(&f.target(&m.read(&result)))
}
