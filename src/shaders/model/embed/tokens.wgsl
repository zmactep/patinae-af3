const TOKENS: u32 = __N__u;
const FEATURE_WIDTH: u32 = 447u;
const C_Z: u32 = 128u;
const C_M: u32 = 64u;
const GRID_WIDTH: u32 = 32768u;
const W_LEFT: u32 = 0u;
const W_RIGHT: u32 = 57216u;
const W_MSA_TARGET: u32 = 151040u;

fn clamp_bin(value: i32, high: i32) -> i32 { return min(max(value, 0), high); }

const PAIR_SOURCE_WIDTH: u32 = 447u;

@group(0) @binding(0) var<storage, read> target_feat: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> left: array<f32>;
@group(0) @binding(3) var<storage, read_write> right: array<f32>;
@group(0) @binding(4) var<storage, read_write> msa_from_target: array<f32>;
@group(0) @binding(5) var<storage, read> pair_source: array<f32>;

const OUTPUTS: u32 = 128u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x + id.y * GRID_WIDTH * 64u;
  if (slot >= TOKENS * OUTPUTS) { return; }
  let token = slot / OUTPUTS;
  let c = slot % OUTPUTS;
  let base = token * FEATURE_WIDTH;
  let pair_base = token * PAIR_SOURCE_WIDTH;
  if (c < C_Z) {
    var left_total = 0.0;
    var right_total = 0.0;
    for (var f = 0u; f < PAIR_SOURCE_WIDTH; f += 1u) {
      let value = pair_source[pair_base + f];
      left_total += value * weights[W_LEFT + f * C_Z + c];
      right_total += value * weights[W_RIGHT + f * C_Z + c];
    }
    left[token * C_Z + c] = left_total;
    right[token * C_Z + c] = right_total;
  }
  if (c < C_M) {
    var total = 0.0;
    for (var f = 0u; f < FEATURE_WIDTH; f += 1u) {
      total += target_feat[base + f] * weights[W_MSA_TARGET + f * C_M + c];
    }
    msa_from_target[token * C_M + c] = total;
  }
}
