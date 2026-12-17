
const N: u32 = __TOKENS__u;
const CHANNELS: u32 = 128u;
const WIDTH: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
// ...as a vec4 index, which is why the packed offset must be a multiple of 4.
const W_QKVG: u32 = 192u;



fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

const ROWS: u32 = 8u;
const WG: u32 = 128u;
@group(0) @binding(0) var<storage, read> normalized: array<f32>;
// 🔴 THE ONLY KERNEL HERE THAT READS THE WEIGHTS AS vec4, and it can because it
// reads nothing but the interleaved q/k/v/gate block. The other three passes
// bind the same buffer as scalars.
@group(0) @binding(1) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> gate: array<f32>;
@group(0) @binding(6) var<uniform> chunk: vec4<u32>;

var<workgroup> act: array<vec4<f32>, 256>;


@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let tile = group.x + group.y * GRID_WIDTH;
  let first = tile * ROWS;
  let live_pairs = chunk.y * N;
  if (first >= live_pairs) { return; }
  let local = local_id.x;

  let row_0 = first + 0u;
  let valid_0 = row_0 < live_pairs;
  let base_0 = select(0u, (first + 0u) * CHANNELS, valid_0);
  let row_1 = first + 1u;
  let valid_1 = row_1 < live_pairs;
  let base_1 = select(0u, (first + 1u) * CHANNELS, valid_1);
  let row_2 = first + 2u;
  let valid_2 = row_2 < live_pairs;
  let base_2 = select(0u, (first + 2u) * CHANNELS, valid_2);
  let row_3 = first + 3u;
  let valid_3 = row_3 < live_pairs;
  let base_3 = select(0u, (first + 3u) * CHANNELS, valid_3);
  let row_4 = first + 4u;
  let valid_4 = row_4 < live_pairs;
  let base_4 = select(0u, (first + 4u) * CHANNELS, valid_4);
  let row_5 = first + 5u;
  let valid_5 = row_5 < live_pairs;
  let base_5 = select(0u, (first + 5u) * CHANNELS, valid_5);
  let row_6 = first + 6u;
  let valid_6 = row_6 < live_pairs;
  let base_6 = select(0u, (first + 6u) * CHANNELS, valid_6);
  let row_7 = first + 7u;
  let valid_7 = row_7 < live_pairs;
  let base_7 = select(0u, (first + 7u) * CHANNELS, valid_7);
  for (var c = local; c < CHANNELS; c += WG) {
    let val_0 = f32(select(0.0, normalized[base_0 + c], valid_0));
    let val_1 = f32(select(0.0, normalized[base_1 + c], valid_1));
    let val_2 = f32(select(0.0, normalized[base_2 + c], valid_2));
    let val_3 = f32(select(0.0, normalized[base_3 + c], valid_3));
    act[0u + c] = vec4<f32>(val_0, val_1, val_2, val_3);
    let val_4 = f32(select(0.0, normalized[base_4 + c], valid_4));
    let val_5 = f32(select(0.0, normalized[base_5 + c], valid_5));
    let val_6 = f32(select(0.0, normalized[base_6 + c], valid_6));
    let val_7 = f32(select(0.0, normalized[base_7 + c], valid_7));
    act[128u + c] = vec4<f32>(val_4, val_5, val_6, val_7);
  }
  workgroupBarrier();

  for (var out = local; out < WIDTH; out += WG) {
  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  var acc4 = vec4<f32>(0.0);
  var acc5 = vec4<f32>(0.0);
  var acc6 = vec4<f32>(0.0);
  var acc7 = vec4<f32>(0.0);

  for (var c = 0u; c < CHANNELS; c += 8u) {
    {
      let cu = c + 0u;
      let w = weights[W_QKVG + cu * WIDTH + out];
      let a_0 = act[0u + cu];
      acc0 += a_0.x * w;
      acc1 += a_0.y * w;
      acc2 += a_0.z * w;
      acc3 += a_0.w * w;
      let a_1 = act[128u + cu];
      acc4 += a_1.x * w;
      acc5 += a_1.y * w;
      acc6 += a_1.z * w;
      acc7 += a_1.w * w;
    }
    {
      let cu = c + 1u;
      let w = weights[W_QKVG + cu * WIDTH + out];
      let a_0 = act[0u + cu];
      acc0 += a_0.x * w;
      acc1 += a_0.y * w;
      acc2 += a_0.z * w;
      acc3 += a_0.w * w;
      let a_1 = act[128u + cu];
      acc4 += a_1.x * w;
      acc5 += a_1.y * w;
      acc6 += a_1.z * w;
      acc7 += a_1.w * w;
    }
    {
      let cu = c + 2u;
      let w = weights[W_QKVG + cu * WIDTH + out];
      let a_0 = act[0u + cu];
      acc0 += a_0.x * w;
      acc1 += a_0.y * w;
      acc2 += a_0.z * w;
      acc3 += a_0.w * w;
      let a_1 = act[128u + cu];
      acc4 += a_1.x * w;
      acc5 += a_1.y * w;
      acc6 += a_1.z * w;
      acc7 += a_1.w * w;
    }
    {
      let cu = c + 3u;
      let w = weights[W_QKVG + cu * WIDTH + out];
      let a_0 = act[0u + cu];
      acc0 += a_0.x * w;
      acc1 += a_0.y * w;
      acc2 += a_0.z * w;
      acc3 += a_0.w * w;
      let a_1 = act[128u + cu];
      acc4 += a_1.x * w;
      acc5 += a_1.y * w;
      acc6 += a_1.z * w;
      acc7 += a_1.w * w;
    }
    {
      let cu = c + 4u;
      let w = weights[W_QKVG + cu * WIDTH + out];
      let a_0 = act[0u + cu];
      acc0 += a_0.x * w;
      acc1 += a_0.y * w;
      acc2 += a_0.z * w;
      acc3 += a_0.w * w;
      let a_1 = act[128u + cu];
      acc4 += a_1.x * w;
      acc5 += a_1.y * w;
      acc6 += a_1.z * w;
      acc7 += a_1.w * w;
    }
    {
      let cu = c + 5u;
      let w = weights[W_QKVG + cu * WIDTH + out];
      let a_0 = act[0u + cu];
      acc0 += a_0.x * w;
      acc1 += a_0.y * w;
      acc2 += a_0.z * w;
      acc3 += a_0.w * w;
      let a_1 = act[128u + cu];
      acc4 += a_1.x * w;
      acc5 += a_1.y * w;
      acc6 += a_1.z * w;
      acc7 += a_1.w * w;
    }
    {
      let cu = c + 6u;
      let w = weights[W_QKVG + cu * WIDTH + out];
      let a_0 = act[0u + cu];
      acc0 += a_0.x * w;
      acc1 += a_0.y * w;
      acc2 += a_0.z * w;
      acc3 += a_0.w * w;
      let a_1 = act[128u + cu];
      acc4 += a_1.x * w;
      acc5 += a_1.y * w;
      acc6 += a_1.z * w;
      acc7 += a_1.w * w;
    }
    {
      let cu = c + 7u;
      let w = weights[W_QKVG + cu * WIDTH + out];
      let a_0 = act[0u + cu];
      acc0 += a_0.x * w;
      acc1 += a_0.y * w;
      acc2 += a_0.z * w;
      acc3 += a_0.w * w;
      let a_1 = act[128u + cu];
      acc4 += a_1.x * w;
      acc5 += a_1.y * w;
      acc6 += a_1.z * w;
      acc7 += a_1.w * w;
    }
  }

  if (first + 0u < live_pairs) {
    let index0 = (first + 0u) * WIDTH + out;
    q[index0] = acc0.x;
    k[index0] = acc0.y;
    v[index0] = acc0.z;
    gate[index0] = acc0.w;
  }
  if (first + 1u < live_pairs) {
    let index1 = (first + 1u) * WIDTH + out;
    q[index1] = acc1.x;
    k[index1] = acc1.y;
    v[index1] = acc1.z;
    gate[index1] = acc1.w;
  }
  if (first + 2u < live_pairs) {
    let index2 = (first + 2u) * WIDTH + out;
    q[index2] = acc2.x;
    k[index2] = acc2.y;
    v[index2] = acc2.z;
    gate[index2] = acc2.w;
  }
  if (first + 3u < live_pairs) {
    let index3 = (first + 3u) * WIDTH + out;
    q[index3] = acc3.x;
    k[index3] = acc3.y;
    v[index3] = acc3.z;
    gate[index3] = acc3.w;
  }
  if (first + 4u < live_pairs) {
    let index4 = (first + 4u) * WIDTH + out;
    q[index4] = acc4.x;
    k[index4] = acc4.y;
    v[index4] = acc4.z;
    gate[index4] = acc4.w;
  }
  if (first + 5u < live_pairs) {
    let index5 = (first + 5u) * WIDTH + out;
    q[index5] = acc5.x;
    k[index5] = acc5.y;
    v[index5] = acc5.z;
    gate[index5] = acc5.w;
  }
  if (first + 6u < live_pairs) {
    let index6 = (first + 6u) * WIDTH + out;
    q[index6] = acc6.x;
    k[index6] = acc6.y;
    v[index6] = acc6.z;
    gate[index6] = acc6.w;
  }
  if (first + 7u < live_pairs) {
    let index7 = (first + 7u) * WIDTH + out;
    q[index7] = acc7.x;
    k[index7] = acc7.y;
    v[index7] = acc7.z;
    gate[index7] = acc7.w;
  }
  }
}