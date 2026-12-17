const KEY_STEP: u32 = __KEY_STEP__u;
const TRANSPOSED: bool = __FLIP__;
const N: u32 = __TOKENS__u;
const PAIRS: u32 = __PAIRS__u;
const HEADS: u32 = 4u;
const SCALE: f32 = 0.17677669529663687;

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> gathered: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> chunk: vec4<u32>;

const HD4: u32 = 8u;
const LANES: u32 = __LANES__u;
const KEYS: u32 = __KEYS__u;
var<workgroup> k_tile: array<vec4<f32>, KEYS * HD4>;
var<workgroup> v_tile: array<vec4<f32>, KEYS * HD4>;

struct Query {
  q0: vec4<f32>,
  q1: vec4<f32>,
  q2: vec4<f32>,
  q3: vec4<f32>,
  q4: vec4<f32>,
  q5: vec4<f32>,
  q6: vec4<f32>,
  q7: vec4<f32>,
}

fn score(query: Query, row: u32, bias_start: u32, j: u32, slot: u32) -> f32 {
  let key = slot * HD4;
  var value = 0.0;
  value += dot(query.q0, k_tile[key + 0u]);
  value += dot(query.q1, k_tile[key + 1u]);
  value += dot(query.q2, k_tile[key + 2u]);
  value += dot(query.q3, k_tile[key + 3u]);
  value += dot(query.q4, k_tile[key + 4u]);
  value += dot(query.q5, k_tile[key + 5u]);
  value += dot(query.q6, k_tile[key + 6u]);
  value += dot(query.q7, k_tile[key + 7u]);
  let key_mask = select(row * N + j, j * N + row, TRANSPOSED);
  var logit = value * SCALE + bias[bias_start + j * N];
  if (mask[key_mask] <= 0.0) { logit -= 1.0e9; }
  return logit;
}

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let i = group.x * LANES + local_id.x;
  let local_row = group.y;
  if (local_row >= chunk.y) { return; }
  let row = chunk.x + local_row;
  let head = group.z;
  // Inactive query lanes must still participate in every tile barrier.
  if (row >= N || head >= HEADS) { return; }
  let live = i < N;
  let local = local_id.x;

  let bias_start = head * PAIRS + min(i, N - 1u);
  let q_base = ((local_row * N + min(i, N - 1u)) * HEADS + head) * HD4;
  let qv0 = q[q_base + 0u];
  let qv1 = q[q_base + 1u];
  let qv2 = q[q_base + 2u];
  let qv3 = q[q_base + 3u];
  let qv4 = q[q_base + 4u];
  let qv5 = q[q_base + 5u];
  let qv6 = q[q_base + 6u];
  let qv7 = q[q_base + 7u];
  let query = Query(qv0,qv1,qv2,qv3,qv4,qv5,qv6,qv7);
  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  var acc4 = vec4<f32>(0.0);
  var acc5 = vec4<f32>(0.0);
  var acc6 = vec4<f32>(0.0);
  var acc7 = vec4<f32>(0.0);
  var running_max = -3.0e38;
  var running_sum = 0.0;

  for (var j0 = 0u; j0 < N; j0 += KEYS) {
    // Finish the previous tile before reusing shared storage.
    workgroupBarrier();
    for (var index = local; index < KEYS * HD4; index += LANES) {
      let j = min(j0 + index / HD4, N - 1u);
      let source = ((local_row * N + j) * HEADS + head) * HD4 + index % HD4;
      k_tile[index] = vec4<f32>(k[source]);
      v_tile[index] = vec4<f32>(v[source]);
    }
    workgroupBarrier();
    for (var slot = 0u; slot < KEYS; slot += KEY_STEP) {
      // MSA and confidence rescale after each key. Keep their reduction
      // order even when sharing the page layout with the 48-layer stack.
      if (KEY_STEP == 1u) {
        let j = j0 + slot;
        if (j < N) {
          let logit = score(query, row, bias_start, j, slot);
          let new_max = max(running_max, logit);
          let previous = exp(running_max - new_max);
          let weight = exp(logit - new_max);
          running_sum = running_sum * previous + weight;
          running_max = new_max;
          acc0 = acc0 * previous + weight * v_tile[slot * HD4 + 0u];
          acc1 = acc1 * previous + weight * v_tile[slot * HD4 + 1u];
          acc2 = acc2 * previous + weight * v_tile[slot * HD4 + 2u];
          acc3 = acc3 * previous + weight * v_tile[slot * HD4 + 3u];
          acc4 = acc4 * previous + weight * v_tile[slot * HD4 + 4u];
          acc5 = acc5 * previous + weight * v_tile[slot * HD4 + 5u];
          acc6 = acc6 * previous + weight * v_tile[slot * HD4 + 6u];
          acc7 = acc7 * previous + weight * v_tile[slot * HD4 + 7u];
        }
        continue;
      }
      // Score eight keys independently before reducing. A missing key
      // contributes zero after exponentiation, even for an all-masked row.
      var logit0 = -3.0e38;
      if (j0 + slot + 0u < N) {
        let j = j0 + slot + 0u;
        logit0 = score(query, row, bias_start, j, slot + 0u);
      }
      var logit1 = -3.0e38;
      if (j0 + slot + 1u < N) {
        let j = j0 + slot + 1u;
        logit1 = score(query, row, bias_start, j, slot + 1u);
      }
      var logit2 = -3.0e38;
      if (j0 + slot + 2u < N) {
        let j = j0 + slot + 2u;
        logit2 = score(query, row, bias_start, j, slot + 2u);
      }
      var logit3 = -3.0e38;
      if (j0 + slot + 3u < N) {
        let j = j0 + slot + 3u;
        logit3 = score(query, row, bias_start, j, slot + 3u);
      }
      var logit4 = -3.0e38;
      if (j0 + slot + 4u < N) {
        let j = j0 + slot + 4u;
        logit4 = score(query, row, bias_start, j, slot + 4u);
      }
      var logit5 = -3.0e38;
      if (j0 + slot + 5u < N) {
        let j = j0 + slot + 5u;
        logit5 = score(query, row, bias_start, j, slot + 5u);
      }
      var logit6 = -3.0e38;
      if (j0 + slot + 6u < N) {
        let j = j0 + slot + 6u;
        logit6 = score(query, row, bias_start, j, slot + 6u);
      }
      var logit7 = -3.0e38;
      if (j0 + slot + 7u < N) {
        let j = j0 + slot + 7u;
        logit7 = score(query, row, bias_start, j, slot + 7u);
      }
      // Rescale the accumulated values only once per eight keys.
      let first = max(max(logit0, logit1), max(logit2, logit3));
      let last = max(max(logit4, logit5), max(logit6, logit7));
      let new_max = max(running_max, max(first, last));
      let previous = exp(running_max - new_max);
      running_max = new_max;
      let w0 = exp(logit0 - new_max);
      let w1 = exp(logit1 - new_max);
      let w2 = exp(logit2 - new_max);
      let w3 = exp(logit3 - new_max);
      let w4 = exp(logit4 - new_max);
      let w5 = exp(logit5 - new_max);
      let w6 = exp(logit6 - new_max);
      let w7 = exp(logit7 - new_max);
      running_sum = running_sum * previous + w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7;
      acc0 = acc0 * previous
           + w0 * v_tile[(slot + 0u) * HD4 + 0u] + w1 * v_tile[(slot + 1u) * HD4 + 0u]
           + w2 * v_tile[(slot + 2u) * HD4 + 0u] + w3 * v_tile[(slot + 3u) * HD4 + 0u]
           + w4 * v_tile[(slot + 4u) * HD4 + 0u] + w5 * v_tile[(slot + 5u) * HD4 + 0u]
           + w6 * v_tile[(slot + 6u) * HD4 + 0u] + w7 * v_tile[(slot + 7u) * HD4 + 0u];
      acc1 = acc1 * previous
           + w0 * v_tile[(slot + 0u) * HD4 + 1u] + w1 * v_tile[(slot + 1u) * HD4 + 1u]
           + w2 * v_tile[(slot + 2u) * HD4 + 1u] + w3 * v_tile[(slot + 3u) * HD4 + 1u]
           + w4 * v_tile[(slot + 4u) * HD4 + 1u] + w5 * v_tile[(slot + 5u) * HD4 + 1u]
           + w6 * v_tile[(slot + 6u) * HD4 + 1u] + w7 * v_tile[(slot + 7u) * HD4 + 1u];
      acc2 = acc2 * previous
           + w0 * v_tile[(slot + 0u) * HD4 + 2u] + w1 * v_tile[(slot + 1u) * HD4 + 2u]
           + w2 * v_tile[(slot + 2u) * HD4 + 2u] + w3 * v_tile[(slot + 3u) * HD4 + 2u]
           + w4 * v_tile[(slot + 4u) * HD4 + 2u] + w5 * v_tile[(slot + 5u) * HD4 + 2u]
           + w6 * v_tile[(slot + 6u) * HD4 + 2u] + w7 * v_tile[(slot + 7u) * HD4 + 2u];
      acc3 = acc3 * previous
           + w0 * v_tile[(slot + 0u) * HD4 + 3u] + w1 * v_tile[(slot + 1u) * HD4 + 3u]
           + w2 * v_tile[(slot + 2u) * HD4 + 3u] + w3 * v_tile[(slot + 3u) * HD4 + 3u]
           + w4 * v_tile[(slot + 4u) * HD4 + 3u] + w5 * v_tile[(slot + 5u) * HD4 + 3u]
           + w6 * v_tile[(slot + 6u) * HD4 + 3u] + w7 * v_tile[(slot + 7u) * HD4 + 3u];
      acc4 = acc4 * previous
           + w0 * v_tile[(slot + 0u) * HD4 + 4u] + w1 * v_tile[(slot + 1u) * HD4 + 4u]
           + w2 * v_tile[(slot + 2u) * HD4 + 4u] + w3 * v_tile[(slot + 3u) * HD4 + 4u]
           + w4 * v_tile[(slot + 4u) * HD4 + 4u] + w5 * v_tile[(slot + 5u) * HD4 + 4u]
           + w6 * v_tile[(slot + 6u) * HD4 + 4u] + w7 * v_tile[(slot + 7u) * HD4 + 4u];
      acc5 = acc5 * previous
           + w0 * v_tile[(slot + 0u) * HD4 + 5u] + w1 * v_tile[(slot + 1u) * HD4 + 5u]
           + w2 * v_tile[(slot + 2u) * HD4 + 5u] + w3 * v_tile[(slot + 3u) * HD4 + 5u]
           + w4 * v_tile[(slot + 4u) * HD4 + 5u] + w5 * v_tile[(slot + 5u) * HD4 + 5u]
           + w6 * v_tile[(slot + 6u) * HD4 + 5u] + w7 * v_tile[(slot + 7u) * HD4 + 5u];
      acc6 = acc6 * previous
           + w0 * v_tile[(slot + 0u) * HD4 + 6u] + w1 * v_tile[(slot + 1u) * HD4 + 6u]
           + w2 * v_tile[(slot + 2u) * HD4 + 6u] + w3 * v_tile[(slot + 3u) * HD4 + 6u]
           + w4 * v_tile[(slot + 4u) * HD4 + 6u] + w5 * v_tile[(slot + 5u) * HD4 + 6u]
           + w6 * v_tile[(slot + 6u) * HD4 + 6u] + w7 * v_tile[(slot + 7u) * HD4 + 6u];
      acc7 = acc7 * previous
           + w0 * v_tile[(slot + 0u) * HD4 + 7u] + w1 * v_tile[(slot + 1u) * HD4 + 7u]
           + w2 * v_tile[(slot + 2u) * HD4 + 7u] + w3 * v_tile[(slot + 3u) * HD4 + 7u]
           + w4 * v_tile[(slot + 4u) * HD4 + 7u] + w5 * v_tile[(slot + 5u) * HD4 + 7u]
           + w6 * v_tile[(slot + 6u) * HD4 + 7u] + w7 * v_tile[(slot + 7u) * HD4 + 7u];
    }
  }

  if (live) {
    gathered[q_base + 0u] = acc0 / running_sum;
    gathered[q_base + 1u] = acc1 / running_sum;
    gathered[q_base + 2u] = acc2 / running_sum;
    gathered[q_base + 3u] = acc3 / running_sum;
    gathered[q_base + 4u] = acc4 / running_sum;
    gathered[q_base + 5u] = acc5 / running_sum;
    gathered[q_base + 6u] = acc6 / running_sum;
    gathered[q_base + 7u] = acc7 / running_sum;
  }
}
