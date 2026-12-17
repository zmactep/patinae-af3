const TOKENS: u32 = __N__u;
const C: u32 = 128u;
const C_TRUNK_SINGLE: u32 = 384u;
const EPSILON: f32 = 1.0e-5;
const P_lnormTrunkSingleCondScale: u32 = 5152u;
const P_lnormTrunkSingleCondOffset: u32 = 5536u;
const P_embedTrunkSingleCond: u32 = 5920u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

@group(0) @binding(0) var<storage, read> trunk_single: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> projected: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let token = id.x;
  if (token >= TOKENS) { return; }
  let base = token * C_TRUNK_SINGLE;
  var norm_s: array<f32, C_TRUNK_SINGLE>;
  var total = 0.0;
  for (var c = 0u; c < C_TRUNK_SINGLE; c += 1u) {
    let v = trunk_single[base + c];
    norm_s[c] = v;
    total += v;
  }
  let mean = total / f32(C_TRUNK_SINGLE);
  var variance = 0.0;
  for (var c = 0u; c < C_TRUNK_SINGLE; c += 1u) {
    let d = norm_s[c] - mean;
    variance += d * d;
  }
  let inverse = inverseSqrt(variance / f32(C_TRUNK_SINGLE) + EPSILON);
  for (var c = 0u; c < C_TRUNK_SINGLE; c += 1u) {
    norm_s[c] = (norm_s[c] - mean) * inverse
      * weights[P_lnormTrunkSingleCondScale + c]
      + weights[P_lnormTrunkSingleCondOffset + c];
  }
  for (var out = 0u; out < C; out += 1u) {
    var value = 0.0;
    for (var c = 0u; c < C_TRUNK_SINGLE; c += 1u) {
      value += norm_s[c] * weights[P_embedTrunkSingleCond + c * C + out];
    }
    projected[token * C + out] = value;
  }
}
