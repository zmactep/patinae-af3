const L: u32 = __N__u;
const CZ: u32 = 64u;

const PAIRS: u32 = L * L;

fn logistic(value: f32) -> f32 {
  return 1.0 / (1.0 + exp(-value));
}

const CONTRACT_ROWS: u32 = 32u;
const CONTRACT_COLUMNS: u32 = 32u;

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

var<workgroup> tile_a: array<vec4<f32>, 72>;
var<workgroup> tile_b: array<vec4<f32>, 64>;

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
) {
  let i0 = group.y * CONTRACT_ROWS + local.y;
  let j0 = group.x * CONTRACT_COLUMNS + local.x;
  let h = group.z;
  let tile_a_index = local.y * 9u + local.x;
  let tile_b_index = local.y * 8u + local.x;
  let i_0 = i0 + 0u;
  let valid_i_0 = i_0 < L;
  let i_1 = i0 + 8u;
  let valid_i_1 = i_1 < L;
  let i_2 = i0 + 16u;
  let valid_i_2 = i_2 < L;
  let i_3 = i0 + 24u;
  let valid_i_3 = i_3 < L;
  let j_0 = j0 + 0u;
  let valid_j_0 = j_0 < L;
  let j_1 = j0 + 8u;
  let valid_j_1 = j_1 < L;
  let j_2 = j0 + 16u;
  let valid_j_2 = j_2 < L;
  let j_3 = j0 + 24u;
  let valid_j_3 = j_3 < L;

  var sum_0 = vec4<f32>(0.0);
  var sum_1 = vec4<f32>(0.0);
  var sum_2 = vec4<f32>(0.0);
  var sum_3 = vec4<f32>(0.0);

  for (var k0 = 0u; k0 < L; k0 += 8u) {
    let a_k = k0 + local.x;
    let b_k = k0 + local.y;
    var staged_a = vec4<f32>(0.0);
    if (a_k < L) {
      {
        let i = i_0;
        if (valid_i_0) { staged_a.x = b[h * PAIRS + a_k * L + i]; }
      }
      {
        let i = i_1;
        if (valid_i_1) { staged_a.y = b[h * PAIRS + a_k * L + i]; }
      }
      {
        let i = i_2;
        if (valid_i_2) { staged_a.z = b[h * PAIRS + a_k * L + i]; }
      }
      {
        let i = i_3;
        if (valid_i_3) { staged_a.w = b[h * PAIRS + a_k * L + i]; }
      }
    }
    var staged_b = vec4<f32>(0.0);
    if (b_k < L) {
      {
        let j = j_0;
        if (valid_j_0) { staged_b.x = a[h * PAIRS + b_k * L + j]; }
      }
      {
        let j = j_1;
        if (valid_j_1) { staged_b.y = a[h * PAIRS + b_k * L + j]; }
      }
      {
        let j = j_2;
        if (valid_j_2) { staged_b.z = a[h * PAIRS + b_k * L + j]; }
      }
      {
        let j = j_3;
        if (valid_j_3) { staged_b.w = a[h * PAIRS + b_k * L + j]; }
      }
    }
    tile_a[tile_a_index] = staged_a;
    tile_b[tile_b_index] = staged_b;
    workgroupBarrier();
    {
      let left = tile_a[local.y * 9u + 0u];
      let right = tile_b[0u + local.x];
      sum_0 += left.x * right;
      sum_1 += left.y * right;
      sum_2 += left.z * right;
      sum_3 += left.w * right;
    }
    {
      let left = tile_a[local.y * 9u + 1u];
      let right = tile_b[8u + local.x];
      sum_0 += left.x * right;
      sum_1 += left.y * right;
      sum_2 += left.z * right;
      sum_3 += left.w * right;
    }
    {
      let left = tile_a[local.y * 9u + 2u];
      let right = tile_b[16u + local.x];
      sum_0 += left.x * right;
      sum_1 += left.y * right;
      sum_2 += left.z * right;
      sum_3 += left.w * right;
    }
    {
      let left = tile_a[local.y * 9u + 3u];
      let right = tile_b[24u + local.x];
      sum_0 += left.x * right;
      sum_1 += left.y * right;
      sum_2 += left.z * right;
      sum_3 += left.w * right;
    }
    {
      let left = tile_a[local.y * 9u + 4u];
      let right = tile_b[32u + local.x];
      sum_0 += left.x * right;
      sum_1 += left.y * right;
      sum_2 += left.z * right;
      sum_3 += left.w * right;
    }
    {
      let left = tile_a[local.y * 9u + 5u];
      let right = tile_b[40u + local.x];
      sum_0 += left.x * right;
      sum_1 += left.y * right;
      sum_2 += left.z * right;
      sum_3 += left.w * right;
    }
    {
      let left = tile_a[local.y * 9u + 6u];
      let right = tile_b[48u + local.x];
      sum_0 += left.x * right;
      sum_1 += left.y * right;
      sum_2 += left.z * right;
      sum_3 += left.w * right;
    }
    {
      let left = tile_a[local.y * 9u + 7u];
      let right = tile_b[56u + local.x];
      sum_0 += left.x * right;
      sum_1 += left.y * right;
      sum_2 += left.z * right;
      sum_3 += left.w * right;
    }
    workgroupBarrier();
  }

  if (valid_i_0) {
    let row = sum_0;
    let row_base_0 = h * PAIRS + i_0 * L;
    if (valid_j_0) { output[row_base_0 + j_0] = row.x; }
      if (valid_j_1) { output[row_base_0 + j_1] = row.y; }
      if (valid_j_2) { output[row_base_0 + j_2] = row.z; }
      if (valid_j_3) { output[row_base_0 + j_3] = row.w; }
  }
  if (valid_i_1) {
    let row = sum_1;
    let row_base_1 = h * PAIRS + i_1 * L;
    if (valid_j_0) { output[row_base_1 + j_0] = row.x; }
      if (valid_j_1) { output[row_base_1 + j_1] = row.y; }
      if (valid_j_2) { output[row_base_1 + j_2] = row.z; }
      if (valid_j_3) { output[row_base_1 + j_3] = row.w; }
  }
  if (valid_i_2) {
    let row = sum_2;
    let row_base_2 = h * PAIRS + i_2 * L;
    if (valid_j_0) { output[row_base_2 + j_0] = row.x; }
      if (valid_j_1) { output[row_base_2 + j_1] = row.y; }
      if (valid_j_2) { output[row_base_2 + j_2] = row.z; }
      if (valid_j_3) { output[row_base_2 + j_3] = row.w; }
  }
  if (valid_i_3) {
    let row = sum_3;
    let row_base_3 = h * PAIRS + i_3 * L;
    if (valid_j_0) { output[row_base_3 + j_0] = row.x; }
      if (valid_j_1) { output[row_base_3 + j_1] = row.y; }
      if (valid_j_2) { output[row_base_3 + j_2] = row.z; }
      if (valid_j_3) { output[row_base_3 + j_3] = row.w; }
  }
}
