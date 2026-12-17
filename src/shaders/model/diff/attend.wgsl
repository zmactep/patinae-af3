// A workgroup shares each key and value between four queries. The reduction
// still uses the original 256 lanes and the value sum walks keys in order.
const N = __N__u;
const KEYS_PER_LANE = (N + 255u) / 256u;
const HEADS = 16u;
const DIM = 48u;
const WIDTH = HEADS * DIM;
const SCALE = 0.14433756729740646;

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<uniform> first_head: u32;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> result: array<vec4<f32>>;

// First reduction scratch, then the weights. One 4 KiB reduction per group.
var<workgroup> scratch: array<vec4<f32>, 256>;

fn score(rows: vec4<u32>, head: u32, key: u32) -> vec4<f32> {
  if (key >= N) { return vec4<f32>(-3.0e38); }
  var sum = vec4<f32>(0.0);
  let base = rows * WIDTH + vec4<u32>(head * DIM);
  for (var c = 0u; c < DIM; c++) {
    let x = vec4<f32>(q[base.x+c], q[base.y+c], q[base.z+c], q[base.w+c]);
    sum += x * k[(head * DIM + c) * N + key];
  }
  let at = rows * N + vec4<u32>(head * N * N + key);
  return sum * SCALE + vec4<f32>(bias[at.x], bias[at.y], bias[at.z], bias[at.w]);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let head = group.y + first_head;
  let first = group.x * 4u;
  let rows = min(vec4<u32>(first) + vec4<u32>(0u,1u,2u,3u), vec4<u32>(N-1u));
  var weights: array<vec4<f32>, KEYS_PER_LANE>;
  var peak = vec4<f32>(-3.0e38);
  for (var i = 0u; i < KEYS_PER_LANE; i++) {
    let value = score(rows, head, lane + i * 256u);
    weights[i] = value;
    peak = max(peak, value);
  }
  scratch[lane] = peak;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { scratch[lane] = max(scratch[lane], scratch[lane+stride]); }
    workgroupBarrier();
  }
  let largest = scratch[0];
  workgroupBarrier();

  var total = vec4<f32>(0.0);
  for (var i = 0u; i < KEYS_PER_LANE; i++) {
    weights[i] = exp(weights[i] - largest);
    total += weights[i];
  }
  scratch[lane] = total;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { scratch[lane] += scratch[lane + stride]; }
    workgroupBarrier();
  }
  // Keep the denominator separate. Dividing before the value reduction
  // would change the FP32 rounding. Only a group of heads is live at once.
  let at = (group.y * ((N + 3u) / 4u) + group.x) * (N + 1u);
  if (lane == 0u) { result[at + N] = scratch[0]; }
  for (var i = 0u; i < KEYS_PER_LANE; i++) {
    let key = lane + i * 256u;
    if (key < N) { result[at + key] = weights[i]; }
  }
}
