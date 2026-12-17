
const N: u32 = __TOKENS__u;
const HEADS: u32 = 16u;
const DIMENSION: u32 = 24u;
const WIDTH: u32 = 384u;
const SCALE: f32 = 0.20412414523193154;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> pair_logits: array<f32>;
@group(0) @binding(4) var<storage, read> seq_mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> gathered: array<f32>;

var<workgroup> staged_q: array<f32, 24>;
var<workgroup> logits: array<f32, __TOKENS__>;
var<workgroup> reduce: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let slot = group.x;
  if (slot >= N * HEADS) { return; }
  let head = slot % HEADS;
  let i = slot / HEADS;
  let local = local_id.x;
  let query_base = i * WIDTH + head * DIMENSION;
  for (var d = local; d < DIMENSION; d += 64u) {
    staged_q[d] = q[query_base + d];
  }
  workgroupBarrier();

  var local_max = -3.0e38;
  for (var j = local; j < N; j += 64u) {
    let key_base = j * WIDTH + head * DIMENSION;
    var dot = 0.0;
    for (var d = 0u; d < DIMENSION; d += 1u) {
      dot += staged_q[d] * k[key_base + d];
    }
    let l = dot * SCALE + pair_logits[head * N * N + i * N + j]
      + 1.0e9 * (seq_mask[j] - 1.0);
    logits[j] = l;
    local_max = max(local_max, l);
  }
  reduce[local] = local_max;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (local < stride) { reduce[local] = max(reduce[local], reduce[local + stride]); }
    workgroupBarrier();
  }
  let largest = reduce[0];
  workgroupBarrier();

  var local_sum = 0.0;
  for (var j = local; j < N; j += 64u) {
    let weight = exp(logits[j] - largest);
    logits[j] = weight;
    local_sum += weight;
  }
  reduce[local] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (local < stride) { reduce[local] += reduce[local + stride]; }
    workgroupBarrier();
  }
  let total = reduce[0];
  workgroupBarrier();

  for (var d = local; d < DIMENSION; d += 64u) {
    var sum = 0.0;
    for (var j = 0u; j < N; j += 1u) {
      sum += logits[j] * v[j * WIDTH + head * DIMENSION + d];
    }
    gathered[i * WIDTH + head * DIMENSION + d] = sum / total;
  }
}