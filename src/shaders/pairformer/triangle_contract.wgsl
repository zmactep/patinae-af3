// A workgroup contracts 32 x 32 pairs in eight-key tiles.
// Incoming uses B[k,i] A[k,j], outgoing uses A[i,k] B[j,k].
const INCOMING: bool = __FLIP__;
const N: u32 = __TOKENS__u;
const FULL: bool = N % 32u == 0u;

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// One extra column separates adjacent rows in the left tile.
var<workgroup> tile_a: array<vec4<f32>, 72>;
var<workgroup> tile_b: array<vec4<f32>, 64>;

@compute @workgroup_size(8, 8)
fn main(@builtin(local_invocation_id) local: vec3<u32>,
        @builtin(workgroup_id) group: vec3<u32>) {
  let plane = group.z * N * N;
  let row = group.y * 32u;
  let col = group.x * 32u;
  // Consecutive lanes always fetch consecutive elements. Transpose
  // through the shared tiles so the contraction loop is identical.
  let channel = select(local.x, local.y, INCOMING);
  let offset = select(local.y, local.x, INCOMING);
  var sum_0 = vec4<f32>(0.0);
  var sum_1 = vec4<f32>(0.0);
  var sum_2 = vec4<f32>(0.0);
  var sum_3 = vec4<f32>(0.0);
  for (var base = 0u; base < N; base += 8u) {
    let k = base + channel;
    var left = vec4<f32>(0.0);
    var right = vec4<f32>(0.0);
    if (FULL || k < N) {
      {
        let i = row + offset + 0u;
        let j = col + offset + 0u;
        if (INCOMING) {
          if (FULL || i < N) { left[0] = b[plane + k * N + i]; }
          if (FULL || j < N) { right[0] = a[plane + k * N + j]; }
        } else {
          if (FULL || i < N) { left[0] = a[plane + i * N + k]; }
          if (FULL || j < N) { right[0] = b[plane + j * N + k]; }
        }
      }
      {
        let i = row + offset + 8u;
        let j = col + offset + 8u;
        if (INCOMING) {
          if (FULL || i < N) { left[1] = b[plane + k * N + i]; }
          if (FULL || j < N) { right[1] = a[plane + k * N + j]; }
        } else {
          if (FULL || i < N) { left[1] = a[plane + i * N + k]; }
          if (FULL || j < N) { right[1] = b[plane + j * N + k]; }
        }
      }
      {
        let i = row + offset + 16u;
        let j = col + offset + 16u;
        if (INCOMING) {
          if (FULL || i < N) { left[2] = b[plane + k * N + i]; }
          if (FULL || j < N) { right[2] = a[plane + k * N + j]; }
        } else {
          if (FULL || i < N) { left[2] = a[plane + i * N + k]; }
          if (FULL || j < N) { right[2] = b[plane + j * N + k]; }
        }
      }
      {
        let i = row + offset + 24u;
        let j = col + offset + 24u;
        if (INCOMING) {
          if (FULL || i < N) { left[3] = b[plane + k * N + i]; }
          if (FULL || j < N) { right[3] = a[plane + k * N + j]; }
        } else {
          if (FULL || i < N) { left[3] = a[plane + i * N + k]; }
          if (FULL || j < N) { right[3] = b[plane + j * N + k]; }
        }
      }
    }
    tile_a[offset * 9u + channel] = left;
    tile_b[channel * 8u + offset] = right;
    workgroupBarrier();
    {
      let x = tile_a[local.y * 9u + 0u];
      let y = tile_b[0u + local.x];
      sum_0 += x.x * y;
      sum_1 += x.y * y;
      sum_2 += x.z * y;
      sum_3 += x.w * y;
    }
    {
      let x = tile_a[local.y * 9u + 1u];
      let y = tile_b[8u + local.x];
      sum_0 += x.x * y;
      sum_1 += x.y * y;
      sum_2 += x.z * y;
      sum_3 += x.w * y;
    }
    {
      let x = tile_a[local.y * 9u + 2u];
      let y = tile_b[16u + local.x];
      sum_0 += x.x * y;
      sum_1 += x.y * y;
      sum_2 += x.z * y;
      sum_3 += x.w * y;
    }
    {
      let x = tile_a[local.y * 9u + 3u];
      let y = tile_b[24u + local.x];
      sum_0 += x.x * y;
      sum_1 += x.y * y;
      sum_2 += x.z * y;
      sum_3 += x.w * y;
    }
    {
      let x = tile_a[local.y * 9u + 4u];
      let y = tile_b[32u + local.x];
      sum_0 += x.x * y;
      sum_1 += x.y * y;
      sum_2 += x.z * y;
      sum_3 += x.w * y;
    }
    {
      let x = tile_a[local.y * 9u + 5u];
      let y = tile_b[40u + local.x];
      sum_0 += x.x * y;
      sum_1 += x.y * y;
      sum_2 += x.z * y;
      sum_3 += x.w * y;
    }
    {
      let x = tile_a[local.y * 9u + 6u];
      let y = tile_b[48u + local.x];
      sum_0 += x.x * y;
      sum_1 += x.y * y;
      sum_2 += x.z * y;
      sum_3 += x.w * y;
    }
    {
      let x = tile_a[local.y * 9u + 7u];
      let y = tile_b[56u + local.x];
      sum_0 += x.x * y;
      sum_1 += x.y * y;
      sum_2 += x.z * y;
      sum_3 += x.w * y;
    }
    workgroupBarrier();
  }
  let col0 = col + local.x;
  {
    let i = row + local.y + 0u;
    if (FULL || i < N) {
      let dst = plane + i * N + col0;
      if (FULL || col0 + 0u < N) { output[dst + 0u] = sum_0[0]; }
      if (FULL || col0 + 8u < N) { output[dst + 8u] = sum_0[1]; }
      if (FULL || col0 + 16u < N) { output[dst + 16u] = sum_0[2]; }
      if (FULL || col0 + 24u < N) { output[dst + 24u] = sum_0[3]; }
    }
  }
  {
    let i = row + local.y + 8u;
    if (FULL || i < N) {
      let dst = plane + i * N + col0;
      if (FULL || col0 + 0u < N) { output[dst + 0u] = sum_1[0]; }
      if (FULL || col0 + 8u < N) { output[dst + 8u] = sum_1[1]; }
      if (FULL || col0 + 16u < N) { output[dst + 16u] = sum_1[2]; }
      if (FULL || col0 + 24u < N) { output[dst + 24u] = sum_1[3]; }
    }
  }
  {
    let i = row + local.y + 16u;
    if (FULL || i < N) {
      let dst = plane + i * N + col0;
      if (FULL || col0 + 0u < N) { output[dst + 0u] = sum_2[0]; }
      if (FULL || col0 + 8u < N) { output[dst + 8u] = sum_2[1]; }
      if (FULL || col0 + 16u < N) { output[dst + 16u] = sum_2[2]; }
      if (FULL || col0 + 24u < N) { output[dst + 24u] = sum_2[3]; }
    }
  }
  {
    let i = row + local.y + 24u;
    if (FULL || i < N) {
      let dst = plane + i * N + col0;
      if (FULL || col0 + 0u < N) { output[dst + 0u] = sum_3[0]; }
      if (FULL || col0 + 8u < N) { output[dst + 8u] = sum_3[1]; }
      if (FULL || col0 + 16u < N) { output[dst + 16u] = sum_3[2]; }
      if (FULL || col0 + 24u < N) { output[dst + 24u] = sum_3[3]; }
    }
  }
}
