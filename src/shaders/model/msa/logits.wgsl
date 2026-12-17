const TOKENS: u32 = __N__u;
const C_Z: u32 = 128u;
const HEADS: u32 = 8u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;
const W_PAIR_SCALE: u32 = 128u;
const W_PAIR_OFFSET: u32 = 256u;
const W_PAIR_LOGITS: u32 = 384u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(2) var<storage, read> key_mask: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> attention: array<f32>;

var<workgroup> w_scale: array<f32, 128>;
var<workgroup> w_offset: array<f32, 128>;
var<workgroup> w_logits: array<f32, 1024>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  for (var c = lane; c < C_Z; c += 64u) {
    w_scale[c] = weights[W_PAIR_SCALE + c];
    w_offset[c] = weights[W_PAIR_OFFSET + c];
  }
  for (var idx = lane; idx < C_Z * HEADS; idx += 64u) {
    w_logits[idx] = weights[W_PAIR_LOGITS + idx];
  }
  workgroupBarrier();
  let pair_index = id.x + id.y * GRID_WIDTH * 64u;
  if (pair_index >= TOKENS * TOKENS) { return; }
  let i = pair_index / TOKENS;
  let j = pair_index % TOKENS;
  let base = pair_index * C_Z;
  var total = 0.0;
  var squares = 0.0;
  for (var c = 0u; c < C_Z; c += 1u) {
    let value = load_pair(base + c);
    total += value;
    squares += value * value;
  }
  let mean = total / f32(C_Z);
  let variance = squares / f32(C_Z) - mean * mean;
  let inverse_std = inverseSqrt(variance + EPSILON);
  var logit_0 = 0.0;
  var logit_1 = 0.0;
  var logit_2 = 0.0;
  var logit_3 = 0.0;
  var logit_4 = 0.0;
  var logit_5 = 0.0;
  var logit_6 = 0.0;
  var logit_7 = 0.0;
  for (var c = 0u; c < C_Z; c += 1u) {
    let value = (load_pair(base + c) - mean) * inverse_std * w_scale[c]
      + w_offset[c];
    let w_base = c * HEADS;
    logit_0 += value * w_logits[w_base + 0u];
    logit_1 += value * w_logits[w_base + 1u];
    logit_2 += value * w_logits[w_base + 2u];
    logit_3 += value * w_logits[w_base + 3u];
    logit_4 += value * w_logits[w_base + 4u];
    logit_5 += value * w_logits[w_base + 5u];
    logit_6 += value * w_logits[w_base + 6u];
    logit_7 += value * w_logits[w_base + 7u];
  }
  let mask_bias = 1.0e9 * (key_mask[j] - 1.0);
  attention[(0u * TOKENS + i) * TOKENS + j] = logit_0 + mask_bias;
  attention[(1u * TOKENS + i) * TOKENS + j] = logit_1 + mask_bias;
  attention[(2u * TOKENS + i) * TOKENS + j] = logit_2 + mask_bias;
  attention[(3u * TOKENS + i) * TOKENS + j] = logit_3 + mask_bias;
  attention[(4u * TOKENS + i) * TOKENS + j] = logit_4 + mask_bias;
  attention[(5u * TOKENS + i) * TOKENS + j] = logit_5 + mask_bias;
  attention[(6u * TOKENS + i) * TOKENS + j] = logit_6 + mask_bias;
  attention[(7u * TOKENS + i) * TOKENS + j] = logit_7 + mask_bias;
}
