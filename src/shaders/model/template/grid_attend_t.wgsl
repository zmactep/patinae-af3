const N: u32 = __N__u;
const PAIRS: u32 = (__N__u * __N__u);
const HEADS: u32 = 4u;
const DIMENSION: u32 = 16u;
const WIDTH: u32 = 64u;
const SCALE: f32 = 0.25;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> gathered: array<vec4<f32>>;

const HD4: u32 = 4u;
var<workgroup> k_tile: array<vec4<f32>, 128>;
var<workgroup> v_tile: array<vec4<f32>, 128>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {

  let i = group.x * 64u + local_id.x;
  let row = group.y;
  let head = group.z;

  if (row >= N || head >= HEADS) { return; }
  let live = i < N;
  let local = local_id.x;

  let q_base = ((row * N + select(0u, i, live)) * HEADS + head) * HD4;
  let qv0 = q[q_base + 0u];
  let qv1 = q[q_base + 1u];
  let qv2 = q[q_base + 2u];
  let qv3 = q[q_base + 3u];
  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  var running_max = -3.0e38;
  var running_sum = 0.0;

  for (var j0 = 0u; j0 < N; j0 += 32u) {

    workgroupBarrier();
    for (var index = local; index < 32u * HD4; index += 64u) {
      let j = min(j0 + index / HD4, N - 1u);
      let source = ((row * N + j) * HEADS + head) * HD4 + index % HD4;
      k_tile[index] = vec4<f32>(k[source]);
      v_tile[index] = vec4<f32>(v[source]);
    }
    workgroupBarrier();
    for (var slot = 0u; slot < 32u; slot += 1u) {
      let j = j0 + slot;
      if (j >= N) { break; }

    var score = 0.0;
    score += dot(qv0, k_tile[slot * HD4 + 0u]);
    score += dot(qv1, k_tile[slot * HD4 + 1u]);
    score += dot(qv2, k_tile[slot * HD4 + 2u]);
    score += dot(qv3, k_tile[slot * HD4 + 3u]);

    let masked = mask[j * N + row];

    var logit = score * SCALE + bias[head * PAIRS + i * N + j];
    if (masked <= 0.0) { logit = logit - 1.0e9; }

    let new_max = max(running_max, logit);
    let previous = exp(running_max - new_max);
    let weight = exp(logit - new_max);
    running_sum = running_sum * previous + weight;
    running_max = new_max;
    acc0 = acc0 * previous + weight * v_tile[slot * HD4 + 0u];
    acc1 = acc1 * previous + weight * v_tile[slot * HD4 + 1u];
    acc2 = acc2 * previous + weight * v_tile[slot * HD4 + 2u];
    acc3 = acc3 * previous + weight * v_tile[slot * HD4 + 3u];
    }
  }

  if (live) {
    gathered[q_base + 0u] = acc0 / running_sum;
    gathered[q_base + 1u] = acc1 / running_sum;
    gathered[q_base + 2u] = acc2 / running_sum;
    gathered[q_base + 3u] = acc3 / running_sum;
  }
}
