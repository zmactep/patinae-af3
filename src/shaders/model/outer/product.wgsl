struct MatmulParameters {
  rows: u32, inner: u32, columns: u32, weight_offset: u32,
  bias_offset: u32, activation: u32, padding: vec2<u32>,
};
@group(0) @binding(0) var<storage, read> left: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> right: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> parameters: MatmulParameters;
@group(0) @binding(3) var<storage, read_write> outer: array<vec4<f32>>;
var<workgroup> a_tile: array<vec4<f32>, 264>;
var<workgroup> b_tile: array<vec4<f32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  let row_origin = group.y * 128u;
  let column_origin = group.x * 128u;
  let tx = li % 16u;
  let ty = li / 16u;
  let column = column_origin + tx * 8u;

  let stride = parameters.columns / 4u;
  var acc_0_0 = vec4<f32>(0.0);
  var acc_0_1 = vec4<f32>(0.0);
  var acc_1_0 = vec4<f32>(0.0);
  var acc_1_1 = vec4<f32>(0.0);
  var acc_2_0 = vec4<f32>(0.0);
  var acc_2_1 = vec4<f32>(0.0);
  var acc_3_0 = vec4<f32>(0.0);
  var acc_3_1 = vec4<f32>(0.0);
  var acc_4_0 = vec4<f32>(0.0);
  var acc_4_1 = vec4<f32>(0.0);
  var acc_5_0 = vec4<f32>(0.0);
  var acc_5_1 = vec4<f32>(0.0);
  var acc_6_0 = vec4<f32>(0.0);
  var acc_6_1 = vec4<f32>(0.0);
  var acc_7_0 = vec4<f32>(0.0);
  var acc_7_1 = vec4<f32>(0.0);
  let a_k_0 = li / 32u;
  let a_mg_0 = li % 32u;
  let a_r_0 = row_origin + a_mg_0 * 4u;
  let a_valid_0 = a_r_0 < parameters.rows;
  let a_col_0 = (parameters.weight_offset + a_r_0) / 4u + a_k_0 * stride;
  let a_idx_0 = a_k_0 * 33u + a_mg_0;
  let b_k_0 = li / 32u;
  let b_c_0 = column_origin + (li % 32u) * 4u;
  let b_valid_0 = b_c_0 < parameters.columns;
  let b_col_0 = b_c_0 / 4u + b_k_0 * stride;
  for (var k0 = 0u; k0 < parameters.inner; k0 += 8u) {
    {
      let k = k0 + a_k_0;
      var value = vec4<f32>(0.0);
      if (k < parameters.inner && a_valid_0) {
        let base = k0 * stride + a_col_0;
        value = left[base];
      }
      a_tile[a_idx_0] = vec4<f32>(value);
    }
    {
      let k = k0 + b_k_0;
      var value = vec4<f32>(0.0);
      if (k < parameters.inner && b_valid_0) {
        let base = k0 * stride + b_col_0;
        value = right[base];
      }
      b_tile[li] = vec4<f32>(value);
    }
    workgroupBarrier();

    {
      let a_0 = a_tile[0u + ty * 2u + 0u];
      let a_1 = a_tile[0u + ty * 2u + 1u];
      let b_0 = b_tile[0u + tx * 2u + 0u];
      let b_1 = b_tile[0u + tx * 2u + 1u];
      acc_0_0 += a_0.x * b_0;
      acc_0_1 += a_0.x * b_1;
      acc_1_0 += a_0.y * b_0;
      acc_1_1 += a_0.y * b_1;
      acc_2_0 += a_0.z * b_0;
      acc_2_1 += a_0.z * b_1;
      acc_3_0 += a_0.w * b_0;
      acc_3_1 += a_0.w * b_1;
      acc_4_0 += a_1.x * b_0;
      acc_4_1 += a_1.x * b_1;
      acc_5_0 += a_1.y * b_0;
      acc_5_1 += a_1.y * b_1;
      acc_6_0 += a_1.z * b_0;
      acc_6_1 += a_1.z * b_1;
      acc_7_0 += a_1.w * b_0;
      acc_7_1 += a_1.w * b_1;
    }
    {
      let a_0 = a_tile[33u + ty * 2u + 0u];
      let a_1 = a_tile[33u + ty * 2u + 1u];
      let b_0 = b_tile[32u + tx * 2u + 0u];
      let b_1 = b_tile[32u + tx * 2u + 1u];
      acc_0_0 += a_0.x * b_0;
      acc_0_1 += a_0.x * b_1;
      acc_1_0 += a_0.y * b_0;
      acc_1_1 += a_0.y * b_1;
      acc_2_0 += a_0.z * b_0;
      acc_2_1 += a_0.z * b_1;
      acc_3_0 += a_0.w * b_0;
      acc_3_1 += a_0.w * b_1;
      acc_4_0 += a_1.x * b_0;
      acc_4_1 += a_1.x * b_1;
      acc_5_0 += a_1.y * b_0;
      acc_5_1 += a_1.y * b_1;
      acc_6_0 += a_1.z * b_0;
      acc_6_1 += a_1.z * b_1;
      acc_7_0 += a_1.w * b_0;
      acc_7_1 += a_1.w * b_1;
    }
    {
      let a_0 = a_tile[66u + ty * 2u + 0u];
      let a_1 = a_tile[66u + ty * 2u + 1u];
      let b_0 = b_tile[64u + tx * 2u + 0u];
      let b_1 = b_tile[64u + tx * 2u + 1u];
      acc_0_0 += a_0.x * b_0;
      acc_0_1 += a_0.x * b_1;
      acc_1_0 += a_0.y * b_0;
      acc_1_1 += a_0.y * b_1;
      acc_2_0 += a_0.z * b_0;
      acc_2_1 += a_0.z * b_1;
      acc_3_0 += a_0.w * b_0;
      acc_3_1 += a_0.w * b_1;
      acc_4_0 += a_1.x * b_0;
      acc_4_1 += a_1.x * b_1;
      acc_5_0 += a_1.y * b_0;
      acc_5_1 += a_1.y * b_1;
      acc_6_0 += a_1.z * b_0;
      acc_6_1 += a_1.z * b_1;
      acc_7_0 += a_1.w * b_0;
      acc_7_1 += a_1.w * b_1;
    }
    {
      let a_0 = a_tile[99u + ty * 2u + 0u];
      let a_1 = a_tile[99u + ty * 2u + 1u];
      let b_0 = b_tile[96u + tx * 2u + 0u];
      let b_1 = b_tile[96u + tx * 2u + 1u];
      acc_0_0 += a_0.x * b_0;
      acc_0_1 += a_0.x * b_1;
      acc_1_0 += a_0.y * b_0;
      acc_1_1 += a_0.y * b_1;
      acc_2_0 += a_0.z * b_0;
      acc_2_1 += a_0.z * b_1;
      acc_3_0 += a_0.w * b_0;
      acc_3_1 += a_0.w * b_1;
      acc_4_0 += a_1.x * b_0;
      acc_4_1 += a_1.x * b_1;
      acc_5_0 += a_1.y * b_0;
      acc_5_1 += a_1.y * b_1;
      acc_6_0 += a_1.z * b_0;
      acc_6_1 += a_1.z * b_1;
      acc_7_0 += a_1.w * b_0;
      acc_7_1 += a_1.w * b_1;
    }
    {
      let a_0 = a_tile[132u + ty * 2u + 0u];
      let a_1 = a_tile[132u + ty * 2u + 1u];
      let b_0 = b_tile[128u + tx * 2u + 0u];
      let b_1 = b_tile[128u + tx * 2u + 1u];
      acc_0_0 += a_0.x * b_0;
      acc_0_1 += a_0.x * b_1;
      acc_1_0 += a_0.y * b_0;
      acc_1_1 += a_0.y * b_1;
      acc_2_0 += a_0.z * b_0;
      acc_2_1 += a_0.z * b_1;
      acc_3_0 += a_0.w * b_0;
      acc_3_1 += a_0.w * b_1;
      acc_4_0 += a_1.x * b_0;
      acc_4_1 += a_1.x * b_1;
      acc_5_0 += a_1.y * b_0;
      acc_5_1 += a_1.y * b_1;
      acc_6_0 += a_1.z * b_0;
      acc_6_1 += a_1.z * b_1;
      acc_7_0 += a_1.w * b_0;
      acc_7_1 += a_1.w * b_1;
    }
    {
      let a_0 = a_tile[165u + ty * 2u + 0u];
      let a_1 = a_tile[165u + ty * 2u + 1u];
      let b_0 = b_tile[160u + tx * 2u + 0u];
      let b_1 = b_tile[160u + tx * 2u + 1u];
      acc_0_0 += a_0.x * b_0;
      acc_0_1 += a_0.x * b_1;
      acc_1_0 += a_0.y * b_0;
      acc_1_1 += a_0.y * b_1;
      acc_2_0 += a_0.z * b_0;
      acc_2_1 += a_0.z * b_1;
      acc_3_0 += a_0.w * b_0;
      acc_3_1 += a_0.w * b_1;
      acc_4_0 += a_1.x * b_0;
      acc_4_1 += a_1.x * b_1;
      acc_5_0 += a_1.y * b_0;
      acc_5_1 += a_1.y * b_1;
      acc_6_0 += a_1.z * b_0;
      acc_6_1 += a_1.z * b_1;
      acc_7_0 += a_1.w * b_0;
      acc_7_1 += a_1.w * b_1;
    }
    {
      let a_0 = a_tile[198u + ty * 2u + 0u];
      let a_1 = a_tile[198u + ty * 2u + 1u];
      let b_0 = b_tile[192u + tx * 2u + 0u];
      let b_1 = b_tile[192u + tx * 2u + 1u];
      acc_0_0 += a_0.x * b_0;
      acc_0_1 += a_0.x * b_1;
      acc_1_0 += a_0.y * b_0;
      acc_1_1 += a_0.y * b_1;
      acc_2_0 += a_0.z * b_0;
      acc_2_1 += a_0.z * b_1;
      acc_3_0 += a_0.w * b_0;
      acc_3_1 += a_0.w * b_1;
      acc_4_0 += a_1.x * b_0;
      acc_4_1 += a_1.x * b_1;
      acc_5_0 += a_1.y * b_0;
      acc_5_1 += a_1.y * b_1;
      acc_6_0 += a_1.z * b_0;
      acc_6_1 += a_1.z * b_1;
      acc_7_0 += a_1.w * b_0;
      acc_7_1 += a_1.w * b_1;
    }
    {
      let a_0 = a_tile[231u + ty * 2u + 0u];
      let a_1 = a_tile[231u + ty * 2u + 1u];
      let b_0 = b_tile[224u + tx * 2u + 0u];
      let b_1 = b_tile[224u + tx * 2u + 1u];
      acc_0_0 += a_0.x * b_0;
      acc_0_1 += a_0.x * b_1;
      acc_1_0 += a_0.y * b_0;
      acc_1_1 += a_0.y * b_1;
      acc_2_0 += a_0.z * b_0;
      acc_2_1 += a_0.z * b_1;
      acc_3_0 += a_0.w * b_0;
      acc_3_1 += a_0.w * b_1;
      acc_4_0 += a_1.x * b_0;
      acc_4_1 += a_1.x * b_1;
      acc_5_0 += a_1.y * b_0;
      acc_5_1 += a_1.y * b_1;
      acc_6_0 += a_1.z * b_0;
      acc_6_1 += a_1.z * b_1;
      acc_7_0 += a_1.w * b_0;
      acc_7_1 += a_1.w * b_1;
    }

    workgroupBarrier();
  }
  {
    let row = row_origin + ty * 8u + 0u;
    if (row < parameters.rows) {
      let row_i = (row / 32u) * parameters.padding.x;
      let row_rem = (row % 32u) * 32u;
      {
        let c0 = column + 0u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_0_0;
        }
      }
      {
        let c0 = column + 4u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_0_1;
        }
      }
    }
  }
  {
    let row = row_origin + ty * 8u + 1u;
    if (row < parameters.rows) {
      let row_i = (row / 32u) * parameters.padding.x;
      let row_rem = (row % 32u) * 32u;
      {
        let c0 = column + 0u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_1_0;
        }
      }
      {
        let c0 = column + 4u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_1_1;
        }
      }
    }
  }
  {
    let row = row_origin + ty * 8u + 2u;
    if (row < parameters.rows) {
      let row_i = (row / 32u) * parameters.padding.x;
      let row_rem = (row % 32u) * 32u;
      {
        let c0 = column + 0u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_2_0;
        }
      }
      {
        let c0 = column + 4u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_2_1;
        }
      }
    }
  }
  {
    let row = row_origin + ty * 8u + 3u;
    if (row < parameters.rows) {
      let row_i = (row / 32u) * parameters.padding.x;
      let row_rem = (row % 32u) * 32u;
      {
        let c0 = column + 0u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_3_0;
        }
      }
      {
        let c0 = column + 4u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_3_1;
        }
      }
    }
  }
  {
    let row = row_origin + ty * 8u + 4u;
    if (row < parameters.rows) {
      let row_i = (row / 32u) * parameters.padding.x;
      let row_rem = (row % 32u) * 32u;
      {
        let c0 = column + 0u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_4_0;
        }
      }
      {
        let c0 = column + 4u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_4_1;
        }
      }
    }
  }
  {
    let row = row_origin + ty * 8u + 5u;
    if (row < parameters.rows) {
      let row_i = (row / 32u) * parameters.padding.x;
      let row_rem = (row % 32u) * 32u;
      {
        let c0 = column + 0u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_5_0;
        }
      }
      {
        let c0 = column + 4u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_5_1;
        }
      }
    }
  }
  {
    let row = row_origin + ty * 8u + 6u;
    if (row < parameters.rows) {
      let row_i = (row / 32u) * parameters.padding.x;
      let row_rem = (row % 32u) * 32u;
      {
        let c0 = column + 0u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_6_0;
        }
      }
      {
        let c0 = column + 4u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_6_1;
        }
      }
    }
  }
  {
    let row = row_origin + ty * 8u + 7u;
    if (row < parameters.rows) {
      let row_i = (row / 32u) * parameters.padding.x;
      let row_rem = (row % 32u) * 32u;
      {
        let c0 = column + 0u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_7_0;
        }
      }
      {
        let c0 = column + 4u;
        if (c0 < parameters.columns) {
          let local_pair = row_i + c0 / 32u;
          let at = local_pair * 1024u + row_rem + c0 % 32u;
          outer[at / 4u] = acc_7_1;
        }
      }
    }
  }
}
