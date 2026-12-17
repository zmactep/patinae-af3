const ROWS: u32 = (__DEPTH__u * __N__u);
const C_M: u32 = 64u;
const WIDTH: u32 = 64u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;
const W_ACT_SCALE: u32 = 0u;
const W_ACT_OFFSET: u32 = 64u;
const W_V: u32 = 1408u;
const W_GATE: u32 = 5504u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read> msa: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> gate: array<f32>;

const PROJECT_ROWS: u32 = 16u;
var<workgroup> normalized: array<f32, 1024>;
var<workgroup> reduce_a: array<f32, 1024>;
var<workgroup> reduce_b: array<f32, 1024>;
var<workgroup> stats: array<vec2<f32>, 16>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let row0 = (group.x + group.y * GRID_WIDTH) * PROJECT_ROWS;
  if (row0 >= ROWS) { return; }
  let local = local_id.x;

  for (var r = 0u; r < PROJECT_ROWS; r += 1u) {
    let base = min(row0 + r, ROWS - 1u) * C_M;
    var total = 0.0;
    var squares = 0.0;
    for (var c = local; c < C_M; c += 64u) {
      let value = msa[base + c];
      normalized[r * C_M + c] = value;
      total += value;
      squares += value * value;
    }
    reduce_a[r * 64u + local] = total;
    reduce_b[r * 64u + local] = squares;
  }
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (local < stride) {
      for (var r = 0u; r < PROJECT_ROWS; r += 1u) {
        reduce_a[r * 64u + local] += reduce_a[r * 64u + local + stride];
        reduce_b[r * 64u + local] += reduce_b[r * 64u + local + stride];
      }
    }
    workgroupBarrier();
  }
  if (local < PROJECT_ROWS) {
    let mean = reduce_a[local * 64u] / f32(C_M);
    let variance = reduce_b[local * 64u] / f32(C_M) - mean * mean;
    stats[local] = vec2<f32>(mean, inverseSqrt(variance + EPSILON));
  }
  workgroupBarrier();
  for (var r = 0u; r < PROJECT_ROWS; r += 1u) {
    for (var c = local; c < C_M; c += 64u) {
      normalized[r * C_M + c] = (normalized[r * C_M + c] - stats[r].x) * stats[r].y * weights[W_ACT_SCALE + c]
        + weights[W_ACT_OFFSET + c];
    }
  }
  workgroupBarrier();

  for (var out = local; out < WIDTH; out += 64u) {
    var value_total: array<f32, 16>;
    var gate_total: array<f32, 16>;
    for (var r = 0u; r < PROJECT_ROWS; r += 1u) { value_total[r] = 0.0; gate_total[r] = 0.0; }
    for (var c = 0u; c < C_M; c += 1u) {
      let wv = weights[W_V + c * WIDTH + out];
      let wg = weights[W_GATE + c * WIDTH + out];
      for (var r = 0u; r < PROJECT_ROWS; r += 1u) {
        let value = normalized[r * C_M + c];
        value_total[r] += value * wv;
        gate_total[r] += value * wg;
      }
    }
    for (var r = 0u; r < PROJECT_ROWS; r += 1u) {
      let row = row0 + r;
      if (row < ROWS) {
        values[row * WIDTH + out] = value_total[r];
        gate[row * WIDTH + out] = gate_total[r];
      }
    }
  }
}
