const ROWS: u32 = (__DEPTH__u * __N__u);
const CHANNELS: u32 = 64u;
const INTERMEDIATE: u32 = 256u;
const WORKGROUP: u32 = 128u;
const TILE: u32 = 1u;
const CHUNK: u32 = 256u;
const BLOCK: u32 = 2u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;
const W_SCALE: u32 = 0u;
const W_OFFSET: u32 = 64u;

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

var<workgroup> normalized: array<f32, 64>;
var<workgroup> gated: array<f32, 256>;
var<workgroup> reduce_a: array<f32, 128>;
var<workgroup> reduce_b: array<f32, 128>;
var<workgroup> row_mean: array<f32, 1>;
var<workgroup> row_inverse_std: array<f32, 1>;

fn swish(value: f32) -> f32 { return value / (f32(1.0) + exp(-value)); }

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {

  let base_row = (group.x + group.y * GRID_WIDTH) * TILE;
  if (base_row >= ROWS) { return; }
  let local = local_id.x;

  for (var g = 0u; g < 1u; g += 1u) {
    let base_0 = min(base_row + g * 1u + 0u, ROWS - 1u) * CHANNELS;
    var total = 0.0;
    var sq_total = 0.0;
    for (var c = local; c < CHANNELS; c += WORKGROUP) {
      var value: f32;
      value = input[base_0 + c];
      total += value;
      sq_total += value * value;
    }
    reduce_a[local] = total;
    reduce_b[local] = sq_total;
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride >>= 1u) {
      if (local < stride) {
        reduce_a[local] += reduce_a[local + stride];
        reduce_b[local] += reduce_b[local + stride];
      }
      workgroupBarrier();
    }
    let mean = reduce_a[0] / f32(f32(CHANNELS));
    let variance = reduce_b[0] / f32(f32(CHANNELS)) - mean * mean;
    if (local == 0u) {
      row_mean[g * 1u + 0u] = mean;
      row_inverse_std[g * 1u + 0u] = inverseSqrt(variance + EPSILON);
    }
    workgroupBarrier();
  }

  for (var c = local; c < CHANNELS; c += WORKGROUP) {
    let scale = weights[W_SCALE + c];
    let offset = weights[W_OFFSET + c];
    for (var g = 0u; g < 1u; g += 1u) {
      var packed: f32;
      {
        let row0 = min(base_row + g * 1u + 0u, ROWS - 1u);
        packed = (input[row0 * CHANNELS + c] - row_mean[g * 1u + 0u])
          * row_inverse_std[g * 1u + 0u] * scale + offset;
      }
      normalized[g * CHANNELS + c] = packed;
    }
  }
  workgroupBarrier();

  let wide = INTERMEDIATE * 2u;
  var sum_0_0: f32 = 0.0;

  for (var chunk0 = 0u; chunk0 < INTERMEDIATE; chunk0 += CHUNK) {

    workgroupBarrier();

    var gate_0_0: f32 = 0.0;
    var value_0_0: f32 = 0.0;
    var gate_1_0: f32 = 0.0;
    var value_1_0: f32 = 0.0;
    let col_base = chunk0 + local;
    for (var c = 0u; c < CHANNELS; c += 1u) {
      let column = c * wide + col_base;
      let x_0 = normalized[0u + c];
      let wg_0 = weights[column + 128u];
      let wv_0 = weights[column + 384u];
      gate_0_0 += x_0 * wg_0;
      value_0_0 += x_0 * wv_0;
      let wg_1 = weights[column + 256u];
      let wv_1 = weights[column + 512u];
      gate_1_0 += x_0 * wg_1;
      value_1_0 += x_0 * wv_1;
    }
    gated[0u + local] = swish(gate_0_0) * value_0_0;
    gated[128u + local] = swish(gate_1_0) * value_1_0;
    workgroupBarrier();

    for (var slot = 0u; slot < CHUNK; slot += 1u) {
      let t2_row = (chunk0 + slot) * CHANNELS + local;
      let g_0 = gated[0u + slot];
      if (local + 0u < CHANNELS) {
        let w_0 = weights[t2_row + 32896u];
      sum_0_0 += g_0 * w_0;
      }
    }
  }

  if (local + 0u < CHANNELS) {
  {
    let c = local + 0u;
    {
      let packed = sum_0_0;
      {
        let row0 = base_row + 0u;
        if (row0 < ROWS) {
          output[row0 * CHANNELS + c] = packed;
        }
      }
    }
  }
  }
}
