struct MatmulParameters {
  rows: u32, inner: u32, columns: u32, weight_offset: u32,
  bias_offset: u32, activation: u32, global_row: u32, output_row: u32,
};
@group(0) @binding(0) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> parameters: MatmulParameters;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> counts: array<f32>;
var<workgroup> a_tile: array<f32, 1056>;
var<workgroup> b_tile: array<vec4<f32>, 512>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  let row_origin = group.y * 64u;
  let column_origin = group.x * 128u;
  let tx = li & 15u;
  let ty = li >> 4u;
  let b_cols4 = parameters.columns >> 2u;
  let bias_0 = weights[((parameters.bias_offset + column_origin) >> 2u) + tx * 2u + 0u];
  let bias_1 = weights[((parameters.bias_offset + column_origin) >> 2u) + tx * 2u + 1u];
  let a_m_0 = li / 4u;
  let a_k4_0 = li % 4u;
  let a_row_0 = row_origin + a_m_0;
  let a_valid_0 = a_row_0 < parameters.rows;
  let a_src_0 = a_row_0 * (parameters.inner >> 2u) + a_k4_0;
  let a_dst_0 = (a_k4_0 * 4u) * 66u + a_m_0;
  let b_k_0 = li / 32u;
  let b_src_0 = ((parameters.weight_offset + column_origin) >> 2u) + b_k_0 * b_cols4 + (li % 32u);
  let b_k_1 = (li + 256u) / 32u;
  let b_src_1 = ((parameters.weight_offset + column_origin) >> 2u) + b_k_1 * b_cols4 + ((li + 256u) % 32u);
  var acc_0_0 = bias_0;
  var acc_0_1 = bias_1;
  var acc_1_0 = bias_0;
  var acc_1_1 = bias_1;
  var acc_2_0 = bias_0;
  var acc_2_1 = bias_1;
  var acc_3_0 = bias_0;
  var acc_3_1 = bias_1;
  for (var k0 = 0u; k0 < parameters.inner; k0 += 16u) {
    {
      var a_vec = vec4<f32>(0.0);
      if (a_valid_0) { a_vec = source[a_src_0 + (k0 >> 2u)]; }
      a_tile[a_dst_0] = f32(a_vec.x);
      a_tile[a_dst_0 + 66u] = f32(a_vec.y);
      a_tile[a_dst_0 + 132u] = f32(a_vec.z);
      a_tile[a_dst_0 + 198u] = f32(a_vec.w);
    }
    b_tile[li] = weights[b_src_0 + k0 * b_cols4];
    b_tile[(li + 256u)] = weights[b_src_1 + k0 * b_cols4];
    workgroupBarrier();

    {
      let a_base = 0u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[0u + tx * 2u + 0u];
      let b_1 = b_tile[0u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 66u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[32u + tx * 2u + 0u];
      let b_1 = b_tile[32u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 132u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[64u + tx * 2u + 0u];
      let b_1 = b_tile[64u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 198u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[96u + tx * 2u + 0u];
      let b_1 = b_tile[96u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 264u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[128u + tx * 2u + 0u];
      let b_1 = b_tile[128u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 330u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[160u + tx * 2u + 0u];
      let b_1 = b_tile[160u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 396u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[192u + tx * 2u + 0u];
      let b_1 = b_tile[192u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 462u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[224u + tx * 2u + 0u];
      let b_1 = b_tile[224u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 528u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[256u + tx * 2u + 0u];
      let b_1 = b_tile[256u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 594u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[288u + tx * 2u + 0u];
      let b_1 = b_tile[288u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 660u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[320u + tx * 2u + 0u];
      let b_1 = b_tile[320u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 726u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[352u + tx * 2u + 0u];
      let b_1 = b_tile[352u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 792u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[384u + tx * 2u + 0u];
      let b_1 = b_tile[384u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 858u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[416u + tx * 2u + 0u];
      let b_1 = b_tile[416u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 924u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[448u + tx * 2u + 0u];
      let b_1 = b_tile[448u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }
    {
      let a_base = 990u + ty * 4u;
      let a_0 = a_tile[a_base];
      let a_1 = a_tile[a_base + 1u];
      let a_2 = a_tile[a_base + 2u];
      let a_3 = a_tile[a_base + 3u];
      let b_0 = b_tile[480u + tx * 2u + 0u];
      let b_1 = b_tile[480u + tx * 2u + 1u];
      acc_0_0 += a_0 * b_0;
      acc_0_1 += a_0 * b_1;
      acc_1_0 += a_1 * b_0;
      acc_1_1 += a_1 * b_1;
      acc_2_0 += a_2 * b_0;
      acc_2_1 += a_2 * b_1;
      acc_3_0 += a_3 * b_0;
      acc_3_1 += a_3 * b_1;
    }

    workgroupBarrier();
  }
  {
    let row = row_origin + ty * 4u + 0u;
    if (row < parameters.rows) {
      let pair = parameters.output_row + row;
      let at4 = ((pair * parameters.columns + column_origin) >> 2u) + tx * 2u;
      let count = counts[parameters.global_row + row];
      output[at4 + 0u] += acc_0_0 / vec4<f32>(1.0e-3 + count);
      output[at4 + 1u] += acc_0_1 / vec4<f32>(1.0e-3 + count);
    }
  }
  {
    let row = row_origin + ty * 4u + 1u;
    if (row < parameters.rows) {
      let pair = parameters.output_row + row;
      let at4 = ((pair * parameters.columns + column_origin) >> 2u) + tx * 2u;
      let count = counts[parameters.global_row + row];
      output[at4 + 0u] += acc_1_0 / vec4<f32>(1.0e-3 + count);
      output[at4 + 1u] += acc_1_1 / vec4<f32>(1.0e-3 + count);
    }
  }
  {
    let row = row_origin + ty * 4u + 2u;
    if (row < parameters.rows) {
      let pair = parameters.output_row + row;
      let at4 = ((pair * parameters.columns + column_origin) >> 2u) + tx * 2u;
      let count = counts[parameters.global_row + row];
      output[at4 + 0u] += acc_2_0 / vec4<f32>(1.0e-3 + count);
      output[at4 + 1u] += acc_2_1 / vec4<f32>(1.0e-3 + count);
    }
  }
  {
    let row = row_origin + ty * 4u + 3u;
    if (row < parameters.rows) {
      let pair = parameters.output_row + row;
      let at4 = ((pair * parameters.columns + column_origin) >> 2u) + tx * 2u;
      let count = counts[parameters.global_row + row];
      output[at4 + 0u] += acc_3_0 / vec4<f32>(1.0e-3 + count);
      output[at4 + 1u] += acc_3_1 / vec4<f32>(1.0e-3 + count);
    }
  }
}
