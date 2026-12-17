const SUBSETS: u32 = (__Q__u / 32u);
const QUERIES: u32 = 32u;
const KEYS: u32 = __K__u;
const QUERY_ROWS: u32 = __Q__u;
const HEADS: u32 = 4u;
const DIMENSION: u32 = 32u;
const WIDTH: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
const SCALE: f32 = 0.17677669529663687;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const BLOCK: u32 = 0u;
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> pair_logits: array<f32>;
@group(0) @binding(4) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(5) var<storage, read> keys_mask: array<f32>;
@group(0) @binding(6) var<storage, read_write> gathered: array<f32>;

var<workgroup> staged_q: array<f32, 32>;
var<workgroup> logits: array<f32, KEYS>;
var<workgroup> reduce: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let slot = group.x + group.y * GRID_WIDTH;
  if (slot >= QUERY_ROWS * HEADS) { return; }
  let head = slot % HEADS;
  let query_index = slot / HEADS;
  let subset = query_index / QUERIES;
  let query = query_index % QUERIES;
  let local = local_id.x;
  let query_base = query_index * WIDTH + head * DIMENSION;
  if (local < DIMENSION) {
    staged_q[local] = q[query_base + local];
  }
  workgroupBarrier();

  let q_mask = queries_mask[query_index];
  let pl_base = (((BLOCK * SUBSETS + subset) * HEADS + head) * QUERIES + query) * KEYS;
  var local_max = -3.0e38;
  for (var key = local; key < KEYS; key += 64u) {
    let key_index = subset * KEYS + key;
    var dot = 0.0;
    let k_base = key_index * WIDTH + head * DIMENSION;
    for (var d = 0u; d < DIMENSION; d += 1u) {
      dot += staged_q[d] * k[k_base + d];
    }

    let bias = 1.0e9 * (q_mask - 1.0) * (keys_mask[key_index] - 1.0);
    let l = dot * SCALE + bias + pair_logits[pl_base + key];
    logits[key] = l;
    local_max = max(local_max, l);
  }
  reduce[local] = local_max;
  workgroupBarrier();
  if (local < 32u) { reduce[local] = max(reduce[local], reduce[local + 32u]); }
  workgroupBarrier();
  if (local < 16u) { reduce[local] = max(reduce[local], reduce[local + 16u]); }
  workgroupBarrier();
  if (local < 8u) { reduce[local] = max(reduce[local], reduce[local + 8u]); }
  workgroupBarrier();
  let m0 = max(max(reduce[0], reduce[4]), max(reduce[2], reduce[6]));
  let m1 = max(max(reduce[1], reduce[5]), max(reduce[3], reduce[7]));
  let largest = max(m0, m1);
  workgroupBarrier();

  var local_sum = 0.0;
  for (var key = local; key < KEYS; key += 64u) {
    let value = exp(logits[key] - largest);
    logits[key] = value;
    local_sum += value;
  }
  reduce[local] = local_sum;
  workgroupBarrier();
  if (local < 32u) { reduce[local] += reduce[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce[local] += reduce[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce[local] += reduce[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce[local] += reduce[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce[local] += reduce[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce[local] += reduce[local + 1u]; }
  workgroupBarrier();
  let total = reduce[0];

  if (local < DIMENSION) {
    var sum = 0.0;
    let v_base = subset * KEYS * WIDTH + head * DIMENSION + local;
    for (var key = 0u; key < KEYS; key += 1u) {
      sum += logits[key] * v[v_base + key * WIDTH];
    }
    gathered[query_base + local] = sum / total;
  }
}
