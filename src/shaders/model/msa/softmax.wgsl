const TOKENS: u32 = __N__u;
const HEADS: u32 = 8u;
const GRID_WIDTH: u32 = 32768u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read_write> attention: array<f32>;

var<workgroup> logits: array<f32, __N__>;
var<workgroup> reduce: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let slot = group.x + group.y * GRID_WIDTH;
  if (slot >= HEADS * TOKENS) { return; }
  let local = local_id.x;

  var local_max = -3.0e38;
  for (var j = local; j < TOKENS; j += 64u) {
    let l = attention[slot * TOKENS + j];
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
  for (var j = local; j < TOKENS; j += 64u) {
    let value = exp(logits[j] - largest);
    logits[j] = value;
    local_sum += value;
  }
  reduce[local] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (local < stride) { reduce[local] += reduce[local + stride]; }
    workgroupBarrier();
  }
  let total = reduce[0];

  for (var j = local; j < TOKENS; j += 64u) {
    attention[slot * TOKENS + j] = logits[j] / total;
  }
}
