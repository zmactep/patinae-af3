const ROWS: u32 = __N__u;
const CHANNELS: u32 = 384u;
const INTERMEDIATE: u32 = 768u;
const WORKGROUP: u32 = 128u;
const TILE: u32 = 4u;
const CHUNK: u32 = 256u;
const BLOCK: u32 = 2u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;
const W_SCALE: u32 = 0u;
const W_OFFSET: u32 = 384u;

@group(0) @binding(0) var<storage, read_write> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;

var<workgroup> normalized: array<vec4<f32>, 384>;
var<workgroup> gated: array<vec4<f32>, 256>;
var<workgroup> reduce_a: array<vec4<f32>, 128>;

fn swish(value: vec4<f32>) -> vec4<f32> { return value / (vec4<f32>(1.0) + exp(-value)); }

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {

  let base_row = (group.x + group.y * GRID_WIDTH) * TILE;
  if (base_row >= ROWS) { return; }
  let local = local_id.x;

  let c_ln_0 = local + 0u;
  let scale_ln_0 = weights[W_SCALE + c_ln_0];
  let offset_ln_0 = weights[W_OFFSET + c_ln_0];
    let c_ln_1 = local + 128u;
  let scale_ln_1 = weights[W_SCALE + c_ln_1];
  let offset_ln_1 = weights[W_OFFSET + c_ln_1];
    let c_ln_2 = local + 256u;
  let scale_ln_2 = weights[W_SCALE + c_ln_2];
  let offset_ln_2 = weights[W_OFFSET + c_ln_2];
  {
    let row_0_0 = min(base_row + 0u, ROWS - 1u);
    let base_0_0 = row_0_0 * CHANNELS;
    let row_0_1 = min(base_row + 1u, ROWS - 1u);
    let base_0_1 = row_0_1 * CHANNELS;
    let row_0_2 = min(base_row + 2u, ROWS - 1u);
    let base_0_2 = row_0_2 * CHANNELS;
    let row_0_3 = min(base_row + 3u, ROWS - 1u);
    let base_0_3 = row_0_3 * CHANNELS;
    var in_0_0: vec4<f32>;
    in_0_0.x = input[base_0_0 + c_ln_0];
    in_0_0.y = input[base_0_1 + c_ln_0];
    in_0_0.z = input[base_0_2 + c_ln_0];
    in_0_0.w = input[base_0_3 + c_ln_0];
    var in_1_0: vec4<f32>;
    in_1_0.x = input[base_0_0 + c_ln_1];
    in_1_0.y = input[base_0_1 + c_ln_1];
    in_1_0.z = input[base_0_2 + c_ln_1];
    in_1_0.w = input[base_0_3 + c_ln_1];
    var in_2_0: vec4<f32>;
    in_2_0.x = input[base_0_0 + c_ln_2];
    in_2_0.y = input[base_0_1 + c_ln_2];
    in_2_0.z = input[base_0_2 + c_ln_2];
    in_2_0.w = input[base_0_3 + c_ln_2];
    var total_0 = in_0_0;

    total_0 += in_1_0;

    total_0 += in_2_0;

    reduce_a[local] = total_0;

    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride >>= 1u) {
      if (local < stride) {
        reduce_a[local] += reduce_a[local + stride];

      }
      workgroupBarrier();
    }
    let mean_0 = reduce_a[0] / vec4<f32>(f32(CHANNELS));
    var centered_total_0 = vec4<f32>(0.0);
    {
      let d_0_0 = in_0_0 - mean_0;
      in_0_0 = d_0_0;
      centered_total_0 += d_0_0 * d_0_0;
    }
    {
      let d_1_0 = in_1_0 - mean_0;
      in_1_0 = d_1_0;
      centered_total_0 += d_1_0 * d_1_0;
    }
    {
      let d_2_0 = in_2_0 - mean_0;
      in_2_0 = d_2_0;
      centered_total_0 += d_2_0 * d_2_0;
    }
    workgroupBarrier();
    reduce_a[local] = centered_total_0;
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride >>= 1u) {
      if (local < stride) { reduce_a[local] += reduce_a[local + stride]; }
      workgroupBarrier();
    }
    let variance_0 = reduce_a[0] / vec4<f32>(f32(CHANNELS));
    let inv_std_0 = inverseSqrt(variance_0 + vec4<f32>(EPSILON));
    {
      let packed_0_0 = (in_0_0) * inv_std_0 * scale_ln_0 + offset_ln_0;
      normalized[0u + c_ln_0] = packed_0_0;
    }
    {
      let packed_1_0 = (in_1_0) * inv_std_0 * scale_ln_1 + offset_ln_1;
      normalized[0u + c_ln_1] = packed_1_0;
    }
    {
      let packed_2_0 = (in_2_0) * inv_std_0 * scale_ln_2 + offset_ln_2;
      normalized[0u + c_ln_2] = packed_2_0;
    }
    workgroupBarrier();
  }

  let wide = INTERMEDIATE * 2u;
  var sum_0_0: vec4<f32> = vec4<f32>(0.0);
  var sum_1_0: vec4<f32> = vec4<f32>(0.0);
  var sum_2_0: vec4<f32> = vec4<f32>(0.0);

  for (var chunk0 = 0u; chunk0 < INTERMEDIATE; chunk0 += CHUNK) {

    workgroupBarrier();

    var gate_0_0: vec4<f32> = vec4<f32>(0.0);
    var value_0_0: vec4<f32> = vec4<f32>(0.0);
    var gate_1_0: vec4<f32> = vec4<f32>(0.0);
    var value_1_0: vec4<f32> = vec4<f32>(0.0);
    let col_base = chunk0 + local;
    for (var c = 0u; c < CHANNELS; c += 1u) {
      let column = c * wide + col_base;
      let x_0 = normalized[0u + c];
      let wg_0 = weights[column + 768u];
      let wv_0 = weights[column + 1536u];
      gate_0_0 += x_0 * wg_0;
      value_0_0 += x_0 * wv_0;
      let wg_1 = weights[column + 896u];
      let wv_1 = weights[column + 1664u];
      gate_1_0 += x_0 * wg_1;
      value_1_0 += x_0 * wv_1;
    }
    gated[0u + local] = swish(gate_0_0) * value_0_0;
    gated[128u + local] = swish(gate_1_0) * value_1_0;
    workgroupBarrier();

    for (var slot = 0u; slot < CHUNK; slot += 1u) {
      let t2_row = (chunk0 + slot) * CHANNELS + local;
      let g_0 = gated[0u + slot];
      let w_0 = weights[t2_row + 590592u];
      sum_0_0 += g_0 * w_0;
      let w_1 = weights[t2_row + 590720u];
      sum_1_0 += g_0 * w_1;
      let w_2 = weights[t2_row + 590848u];
      sum_2_0 += g_0 * w_2;
    }
  }

  {
    let c = local + 0u;
    {
      let packed = sum_0_0;
      {
        let row0 = base_row + 0u;
        if (row0 < ROWS) {
          input[row0 * CHANNELS + c] += packed.x;
        }
      }
      {
        let row1 = base_row + 1u;
        if (row1 < ROWS) {
          input[row1 * CHANNELS + c] += packed.y;
        }
      }
      {
        let row2 = base_row + 2u;
        if (row2 < ROWS) {
          input[row2 * CHANNELS + c] += packed.z;
        }
      }
      {
        let row3 = base_row + 3u;
        if (row3 < ROWS) {
          input[row3 * CHANNELS + c] += packed.w;
        }
      }
    }
  }
  {
    let c = local + 128u;
    {
      let packed = sum_1_0;
      {
        let row0 = base_row + 0u;
        if (row0 < ROWS) {
          input[row0 * CHANNELS + c] += packed.x;
        }
      }
      {
        let row1 = base_row + 1u;
        if (row1 < ROWS) {
          input[row1 * CHANNELS + c] += packed.y;
        }
      }
      {
        let row2 = base_row + 2u;
        if (row2 < ROWS) {
          input[row2 * CHANNELS + c] += packed.z;
        }
      }
      {
        let row3 = base_row + 3u;
        if (row3 < ROWS) {
          input[row3 * CHANNELS + c] += packed.w;
        }
      }
    }
  }
  {
    let c = local + 256u;
    {
      let packed = sum_2_0;
      {
        let row0 = base_row + 0u;
        if (row0 < ROWS) {
          input[row0 * CHANNELS + c] += packed.x;
        }
      }
      {
        let row1 = base_row + 1u;
        if (row1 < ROWS) {
          input[row1 * CHANNELS + c] += packed.y;
        }
      }
      {
        let row2 = base_row + 2u;
        if (row2 < ROWS) {
          input[row2 * CHANNELS + c] += packed.z;
        }
      }
      {
        let row3 = base_row + 3u;
        if (row3 < ROWS) {
          input[row3 * CHANNELS + c] += packed.w;
        }
      }
    }
  }
}
