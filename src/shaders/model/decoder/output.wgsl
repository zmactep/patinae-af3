const TOKENS: u32 = __N__u;
const DENSE: u32 = 24u;
const C: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 1.0e-5;
const P_atomFeaturesLayerNormScale: u32 = 98512u;
const P_atomFeaturesLayerNormOffset: u32 = 98640u;
const P_atomFeaturesToPositionUpdate: u32 = 98768u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const G_QTA_IDX: u32 = 4u * (__Q__u + __KR__u);
const G_QTA_MASK: u32 = 4u * (__Q__u + __KR__u) + 24u * __N__u;

@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(2) var<storage, read> gathers: array<i32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> update: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x + id.y * GRID_WIDTH * 64u;
  if (slot >= TOKENS * DENSE) { return; }

  if (gathers[G_QTA_MASK + slot] == 0) {
    for (var axis = 0u; axis < 3u; axis += 1u) { update[slot * 3u + axis] = 0.0; }
    return;
  }
  let row = u32(max(gathers[G_QTA_IDX + slot], 0));
  let rBase = row * C;
  let qm = queries_mask[row];

  var norm_act: array<f32, C>;
  var total = 0.0;
  for (var c = 0u; c < C; c += 1u) {
    let v = act[rBase + c] * qm;
    norm_act[c] = v;
    total += v;
  }
  let mean = total / f32(C);
  var variance = 0.0;
  for (var c = 0u; c < C; c += 1u) {
    let d = norm_act[c] - mean;
    variance += d * d;
  }
  let inverse = inverseSqrt(variance / f32(C) + EPSILON);
  var v0 = 0.0;
  var v1 = 0.0;
  var v2 = 0.0;
  for (var c = 0u; c < C; c += 1u) {
    let n_c = (norm_act[c] - mean) * inverse
      * weights[P_atomFeaturesLayerNormScale + c]
      + weights[P_atomFeaturesLayerNormOffset + c];
    let wBase = P_atomFeaturesToPositionUpdate + c * 3u;
    v0 += n_c * weights[wBase];
    v1 += n_c * weights[wBase + 1u];
    v2 += n_c * weights[wBase + 2u];
  }
  update[slot * 3u] = v0;
  update[slot * 3u + 1u] = v1;
  update[slot * 3u + 2u] = v2;
}
