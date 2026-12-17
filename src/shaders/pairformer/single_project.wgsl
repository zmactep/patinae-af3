
const N: u32 = __TOKENS__u;
const CHANNELS: u32 = 384u;
const WIDTH: u32 = 384u;
const EPSILON: f32 = 0.00001;
const W_NORM_SCALE: u32 = 0u;
const W_NORM_OFFSET: u32 = 384u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read> single: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> gate: array<f32>;

var<workgroup> act: array<vec4<f32>, 384>;
var<workgroup> reduce_a: array<vec4<f32>, 64>;
var<workgroup> reduce_b: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let token = (group.x / 3u) * 4u;
  let split = group.x % 3u;
  if (token >= N) { return; }
  let local = local_id.x;
  let row_0 = min(token, N - 1u);
  let row_1 = min(token + 1u, N - 1u);
  let row_2 = min(token + 2u, N - 1u);
  let row_3 = min(token + 3u, N - 1u);
  let base_0 = row_0 * CHANNELS;
  let base_1 = row_1 * CHANNELS;
  let base_2 = row_2 * CHANNELS;
  let base_3 = row_3 * CHANNELS;
  var total = vec4<f32>(0.0);
  var squares = vec4<f32>(0.0);
  for (var c = local; c < CHANNELS; c += 64u) {
    let value = vec4<f32>(single[base_0 + c], single[base_1 + c], single[base_2 + c], single[base_3 + c]);
    total += value;
    squares += value * value;
  }
  reduce_a[local] = total;
  reduce_b[local] = squares;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (local < stride) {
      reduce_a[local] += reduce_a[local + stride];
      reduce_b[local] += reduce_b[local + stride];
    }
    workgroupBarrier();
  }
  let mean = reduce_a[0] / f32(CHANNELS);
  let variance = reduce_b[0] / f32(CHANNELS) - mean * mean;
  let inv_0 = inverseSqrt(variance.x + EPSILON);
  let inv_1 = inverseSqrt(variance.y + EPSILON);
  let inv_2 = inverseSqrt(variance.z + EPSILON);
  let inv_3 = inverseSqrt(variance.w + EPSILON);
  workgroupBarrier();
  for (var c = local; c < CHANNELS; c += 64u) {
    let scale = weights[W_NORM_SCALE + c];
    let offset = weights[W_NORM_OFFSET + c];
    act[c] = vec4<f32>(
      (single[base_0 + c] - mean.x) * inv_0 * scale + offset,
      (single[base_1 + c] - mean.y) * inv_1 * scale + offset,
      (single[base_2 + c] - mean.z) * inv_2 * scale + offset,
      (single[base_3 + c] - mean.w) * inv_3 * scale + offset);
  }
  workgroupBarrier();

  // All four are (channels, width): channels first, no transpose_weights.
  //
  // 🔴 EVERY OUTPUT THIS INVOCATION OWNS IS ACCUMULATED AT ONCE, so the
  // normalised token is read from workgroup memory once for all of them rather
  // than once each. Output-outer, channel-inner, it read CHANNELS activations
  // per output; blocked, it reads them once and buys PER_THREAD * 4 times the
  // multiply-adds from them.
  let out0 = split * 128u + local;
  var q_total_0 = vec4<f32>(weights[148224u + out0]);   // ...and only q has one.
  var k_total_0 = vec4<f32>(0.0);
  var v_total_0 = vec4<f32>(0.0);
  var gate_total_0 = vec4<f32>(0.0);
  var q_total_1 = vec4<f32>(weights[148288u + out0]);   // ...and only q has one.
  var k_total_1 = vec4<f32>(0.0);
  var v_total_1 = vec4<f32>(0.0);
  var gate_total_1 = vec4<f32>(0.0);
  for (var c = 0u; c < CHANNELS; c += 4u) {
    {
    let x = act[(c + 0u)];
    let row = (c + 0u) * WIDTH + out0;
    q_total_0 += x * weights[row + 768u];
    k_total_0 += x * weights[row + 148608u];
    v_total_0 += x * weights[row + 296064u];
    gate_total_0 += x * weights[row + 443520u];
    q_total_1 += x * weights[row + 832u];
    k_total_1 += x * weights[row + 148672u];
    v_total_1 += x * weights[row + 296128u];
    gate_total_1 += x * weights[row + 443584u];
    }
    {
    let x = act[(c + 1u)];
    let row = (c + 1u) * WIDTH + out0;
    q_total_0 += x * weights[row + 768u];
    k_total_0 += x * weights[row + 148608u];
    v_total_0 += x * weights[row + 296064u];
    gate_total_0 += x * weights[row + 443520u];
    q_total_1 += x * weights[row + 832u];
    k_total_1 += x * weights[row + 148672u];
    v_total_1 += x * weights[row + 296128u];
    gate_total_1 += x * weights[row + 443584u];
    }
    {
    let x = act[(c + 2u)];
    let row = (c + 2u) * WIDTH + out0;
    q_total_0 += x * weights[row + 768u];
    k_total_0 += x * weights[row + 148608u];
    v_total_0 += x * weights[row + 296064u];
    gate_total_0 += x * weights[row + 443520u];
    q_total_1 += x * weights[row + 832u];
    k_total_1 += x * weights[row + 148672u];
    v_total_1 += x * weights[row + 296128u];
    gate_total_1 += x * weights[row + 443584u];
    }
    {
    let x = act[(c + 3u)];
    let row = (c + 3u) * WIDTH + out0;
    q_total_0 += x * weights[row + 768u];
    k_total_0 += x * weights[row + 148608u];
    v_total_0 += x * weights[row + 296064u];
    gate_total_0 += x * weights[row + 443520u];
    q_total_1 += x * weights[row + 832u];
    k_total_1 += x * weights[row + 148672u];
    v_total_1 += x * weights[row + 296128u];
    gate_total_1 += x * weights[row + 443584u];
    }
  }
  if (token + 0u < N) {
    let out_base_0 = (token + 0u) * WIDTH + out0;
    q[out_base_0 + 0u] = q_total_0.x;
    k[out_base_0 + 0u] = k_total_0.x;
    v[out_base_0 + 0u] = v_total_0.x;
    gate[out_base_0 + 0u] = gate_total_0.x;
    q[out_base_0 + 64u] = q_total_1.x;
    k[out_base_0 + 64u] = k_total_1.x;
    v[out_base_0 + 64u] = v_total_1.x;
    gate[out_base_0 + 64u] = gate_total_1.x;
  }
  if (token + 1u < N) {
    let out_base_1 = (token + 1u) * WIDTH + out0;
    q[out_base_1 + 0u] = q_total_0.y;
    k[out_base_1 + 0u] = k_total_0.y;
    v[out_base_1 + 0u] = v_total_0.y;
    gate[out_base_1 + 0u] = gate_total_0.y;
    q[out_base_1 + 64u] = q_total_1.y;
    k[out_base_1 + 64u] = k_total_1.y;
    v[out_base_1 + 64u] = v_total_1.y;
    gate[out_base_1 + 64u] = gate_total_1.y;
  }
  if (token + 2u < N) {
    let out_base_2 = (token + 2u) * WIDTH + out0;
    q[out_base_2 + 0u] = q_total_0.z;
    k[out_base_2 + 0u] = k_total_0.z;
    v[out_base_2 + 0u] = v_total_0.z;
    gate[out_base_2 + 0u] = gate_total_0.z;
    q[out_base_2 + 64u] = q_total_1.z;
    k[out_base_2 + 64u] = k_total_1.z;
    v[out_base_2 + 64u] = v_total_1.z;
    gate[out_base_2 + 64u] = gate_total_1.z;
  }
  if (token + 3u < N) {
    let out_base_3 = (token + 3u) * WIDTH + out0;
    q[out_base_3 + 0u] = q_total_0.w;
    k[out_base_3 + 0u] = k_total_0.w;
    v[out_base_3 + 0u] = v_total_0.w;
    gate[out_base_3 + 0u] = gate_total_0.w;
    q[out_base_3 + 64u] = q_total_1.w;
    k[out_base_3 + 64u] = k_total_1.w;
    v[out_base_3 + 64u] = v_total_1.w;
    gate[out_base_3 + 64u] = gate_total_1.w;
  }
}