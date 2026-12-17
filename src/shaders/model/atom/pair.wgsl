const TOKENS: u32 = __N__u;
const C_PAIR: u32 = 16u;
const C_TRUNK_PAIR: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 1.0e-5;
const P_lnormTrunkPairCondScale: u32 = 55072u;
const P_lnormTrunkPairCondOffset: u32 = 55200u;
const P_embedTrunkPairCond: u32 = 55328u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

@group(0) @binding(0) var<storage, read> trunk_pair: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> projected: array<f32>;

@group(0) @binding(3) var<uniform> region: vec4<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = region.x + id.x + id.y * GRID_WIDTH * 64u;
  if (row >= region.y) { return; }
  let base = (row - region.x) * region.z;
  var norm_p: array<f32, C_TRUNK_PAIR>;
  var total = 0.0;
  for (var c = 0u; c < C_TRUNK_PAIR; c += 1u) {
    let v = trunk_pair[base + c];
    norm_p[c] = v;
    total += v;
  }
  let mean = total / f32(C_TRUNK_PAIR);
  var variance = 0.0;
  for (var c = 0u; c < C_TRUNK_PAIR; c += 1u) {
    let d = norm_p[c] - mean;
    variance += d * d;
  }
  let inverse = inverseSqrt(variance / f32(C_TRUNK_PAIR) + EPSILON);
  for (var c = 0u; c < C_TRUNK_PAIR; c += 1u) {
    norm_p[c] = (norm_p[c] - mean) * inverse
      * weights[P_lnormTrunkPairCondScale + c]
      + weights[P_lnormTrunkPairCondOffset + c];
  }
  for (var out = 0u; out < C_PAIR; out += 1u) {
    var value = 0.0;
    for (var c = 0u; c < C_TRUNK_PAIR; c += 1u) {
      value += norm_p[c] * weights[P_embedTrunkPairCond + c * C_PAIR + out];
    }
    projected[row * C_PAIR + out] = value;
  }
}
