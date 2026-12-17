// One workgroup owns a row. All lanes finish reading the recycled row
// into workgroup memory before replacing their own elements.
const TOKENS: u32 = __N__u;
const FEATURE_WIDTH: u32 = 447u;
const C_S: u32 = 384u;
const EPSILON: f32 = 0.00001;
const W_SINGLE: u32 = 179648u;
const W_PREV_SINGLE_SCALE: u32 = 351296u;
const W_PREV_SINGLE_OFFSET: u32 = 351680u;
const W_PREV_SINGLE: u32 = 352064u;

fn clamp_bin(value: i32, high: i32) -> i32 { return min(max(value, 0), high); }

@group(0) @binding(0) var<storage, read> target_feat: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> single: array<f32>;

var<workgroup> normalized: array<f32, 384>;
var<workgroup> reduce_a: array<f32, 64>;
var<workgroup> reduce_b: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let token = group.x;
  if (token >= TOKENS) { return; }
  let local = local_id.x;
  let base = token * C_S;

  var total = 0.0;
  var squares = 0.0;
  for (var c = local; c < C_S; c += 64u) {
    let value = single[base + c];
    total += value;
    squares += value * value;
  }
  reduce_a[local] = total;
  reduce_b[local] = squares;
  workgroupBarrier();
  if (local < 32u) { reduce_a[local] += reduce_a[local + 32u]; reduce_b[local] += reduce_b[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_a[local] += reduce_a[local + 16u]; reduce_b[local] += reduce_b[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_a[local] += reduce_a[local + 8u]; reduce_b[local] += reduce_b[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_a[local] += reduce_a[local + 4u]; reduce_b[local] += reduce_b[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_a[local] += reduce_a[local + 2u]; reduce_b[local] += reduce_b[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_a[local] += reduce_a[local + 1u]; reduce_b[local] += reduce_b[local + 1u]; }
  workgroupBarrier();
  let mean = reduce_a[0] / f32(C_S);
  let variance = reduce_b[0] / f32(C_S) - mean * mean;
  let inverse_std = inverseSqrt(variance + EPSILON);
  workgroupBarrier();
  for (var c = local; c < C_S; c += 64u) {
    normalized[c] = (single[base + c] - mean) * inverse_std
      * weights[W_PREV_SINGLE_SCALE + c] + weights[W_PREV_SINGLE_OFFSET + c];
  }
  workgroupBarrier();

  var value_0 = 0.0;
  var value_1 = 0.0;
  var value_2 = 0.0;
  var value_3 = 0.0;
  var value_4 = 0.0;
  var value_5 = 0.0;
  let tf_base = token * FEATURE_WIDTH;
  for (var f = 0u; f < FEATURE_WIDTH; f += 1u) {
    let tf = target_feat[tf_base + f];
    let w_row = W_SINGLE + f * C_S + local;
    value_0 += tf * weights[w_row + 0u];
    value_1 += tf * weights[w_row + 64u];
    value_2 += tf * weights[w_row + 128u];
    value_3 += tf * weights[w_row + 192u];
    value_4 += tf * weights[w_row + 256u];
    value_5 += tf * weights[w_row + 320u];
  }
  for (var k = 0u; k < C_S; k += 1u) {
    let nk = normalized[k];
    let w_row = W_PREV_SINGLE + k * C_S + local;
    value_0 += nk * weights[w_row + 0u];
    value_1 += nk * weights[w_row + 64u];
    value_2 += nk * weights[w_row + 128u];
    value_3 += nk * weights[w_row + 192u];
    value_4 += nk * weights[w_row + 256u];
    value_5 += nk * weights[w_row + 320u];
  }
  single[base + local + 0u] = value_0;
  single[base + local + 64u] = value_1;
  single[base + local + 128u] = value_2;
  single[base + local + 192u] = value_3;
  single[base + local + 256u] = value_4;
  single[base + local + 320u] = value_5;
}
