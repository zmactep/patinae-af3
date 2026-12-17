
const N: u32 = __TOKENS__u;
const PAIRS: u32 = __PAIRS__u;
const CHANNELS: u32 = 128u;
const WIDTH: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
// ...as a vec4 index, which is why the packed offset must be a multiple of 4.
const W_OUT: u32 = 66304u;



fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

const OUT_ROWS: u32 = 8u;
@group(0) @binding(0) var<storage, read> gathered: array<f32>;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> chunk: vec4<u32>;

// OUT_ROWS gated rows, so one read of the output matrix serves all of them.
var<workgroup> gated: array<vec4<f32>, 256>;

// ONE LANE PER WIDTH ELEMENT WAS A CEILING, AND OpenDDE'S WIDTH IS 384.
// This asked for as many invocations as the attention is wide - 4 heads of 32
// for AlphaFold 3's template, 12 of 32 for OpenDDE's trunk - and WebGPU
// guarantees only 256. So OpenDDE's pipeline could not be created at all on a
// conforming minimum device: workgroup_size(384) exceeds the maximum allowed
// (256, 256, 64). Every other model is 128 or 256 wide. The staging loop
// strides now, exactly as the channel loop below always did, and where the
// width already fits the lane count this is the kernel it was.
@group(0) @binding(5) var<storage, read_write> output1: array<f32>;
@group(0) @binding(6) var<storage, read_write> output2: array<f32>;
@group(0) @binding(7) var<storage, read_write> output3: array<f32>;

const PAGE_SIZE: u32 = ((N + __PAGES__u - 1u) / __PAGES__u) * N * CHANNELS;
fn add_pair(index: u32, value: f32) {
  let i = index % PAGE_SIZE;
  switch index / PAGE_SIZE {
    case 1u: { output1[i] += value; }
    case 2u: { output2[i] += value; }
    case 3u: { output3[i] += value; }
    default: { output[i] += value; }
  }
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let first = (group.x + group.y * GRID_WIDTH) * OUT_ROWS;
  let live_pairs = chunk.y * N;
  if (first >= live_pairs) { return; }
  let local = local_id.x;

  // 🔴 THE TAIL IS ZEROED, NOT SKIPPED, for the reason the projection kernel
  // gives: PAIRS is rarely a multiple of the tile, and uninitialised workgroup
  // memory would reach real rows sharing the tile.
  let row_0 = first + 0u;
  let valid_0 = row_0 < live_pairs;
  let base_0 = select(0u, row_0 * WIDTH, valid_0);
  let dst_base_0 = select(0u, (((chunk.x * N + row_0) % N) * N + (chunk.x * N + row_0) / N) * CHANNELS, valid_0);
  let row_1 = first + 1u;
  let valid_1 = row_1 < live_pairs;
  let base_1 = select(0u, row_1 * WIDTH, valid_1);
  let dst_base_1 = select(0u, (((chunk.x * N + row_1) % N) * N + (chunk.x * N + row_1) / N) * CHANNELS, valid_1);
  let row_2 = first + 2u;
  let valid_2 = row_2 < live_pairs;
  let base_2 = select(0u, row_2 * WIDTH, valid_2);
  let dst_base_2 = select(0u, (((chunk.x * N + row_2) % N) * N + (chunk.x * N + row_2) / N) * CHANNELS, valid_2);
  let row_3 = first + 3u;
  let valid_3 = row_3 < live_pairs;
  let base_3 = select(0u, row_3 * WIDTH, valid_3);
  let dst_base_3 = select(0u, (((chunk.x * N + row_3) % N) * N + (chunk.x * N + row_3) / N) * CHANNELS, valid_3);
  let row_4 = first + 4u;
  let valid_4 = row_4 < live_pairs;
  let base_4 = select(0u, row_4 * WIDTH, valid_4);
  let dst_base_4 = select(0u, (((chunk.x * N + row_4) % N) * N + (chunk.x * N + row_4) / N) * CHANNELS, valid_4);
  let row_5 = first + 5u;
  let valid_5 = row_5 < live_pairs;
  let base_5 = select(0u, row_5 * WIDTH, valid_5);
  let dst_base_5 = select(0u, (((chunk.x * N + row_5) % N) * N + (chunk.x * N + row_5) / N) * CHANNELS, valid_5);
  let row_6 = first + 6u;
  let valid_6 = row_6 < live_pairs;
  let base_6 = select(0u, row_6 * WIDTH, valid_6);
  let dst_base_6 = select(0u, (((chunk.x * N + row_6) % N) * N + (chunk.x * N + row_6) / N) * CHANNELS, valid_6);
  let row_7 = first + 7u;
  let valid_7 = row_7 < live_pairs;
  let base_7 = select(0u, row_7 * WIDTH, valid_7);
  let dst_base_7 = select(0u, (((chunk.x * N + row_7) % N) * N + (chunk.x * N + row_7) / N) * CHANNELS, valid_7);
  for (var w = local; w < WIDTH; w += 128u) {
    let idx_0 = base_0 + w;
    let val_0 = select(0.0, gathered[idx_0]
      * logistic(gate[idx_0]), valid_0);
    let idx_1 = base_1 + w;
    let val_1 = select(0.0, gathered[idx_1]
      * logistic(gate[idx_1]), valid_1);
    let idx_2 = base_2 + w;
    let val_2 = select(0.0, gathered[idx_2]
      * logistic(gate[idx_2]), valid_2);
    let idx_3 = base_3 + w;
    let val_3 = select(0.0, gathered[idx_3]
      * logistic(gate[idx_3]), valid_3);
    gated[0u + w] = vec4<f32>(vec4<f32>(val_0, val_1, val_2, val_3));
    let idx_4 = base_4 + w;
    let val_4 = select(0.0, gathered[idx_4]
      * logistic(gate[idx_4]), valid_4);
    let idx_5 = base_5 + w;
    let val_5 = select(0.0, gathered[idx_5]
      * logistic(gate[idx_5]), valid_5);
    let idx_6 = base_6 + w;
    let val_6 = select(0.0, gathered[idx_6]
      * logistic(gate[idx_6]), valid_6);
    let idx_7 = base_7 + w;
    let val_7 = select(0.0, gathered[idx_7]
      * logistic(gate[idx_7]), valid_7);
    gated[128u + w] = vec4<f32>(vec4<f32>(val_4, val_5, val_6, val_7));
  }
  workgroupBarrier();

  for (var c = local; c < CHANNELS; c += 128u) {
    var sum0 = vec4<f32>(0.0);
    var sum1 = vec4<f32>(0.0);
    for (var w = 0u; w < WIDTH; w += 8u) {
      {
        let wu = w + 0u;
        let weight = weights[W_OUT + wu * CHANNELS + c];
        sum0 += gated[0u + wu] * weight;
        sum1 += gated[128u + wu] * weight;
      }
      {
        let wu = w + 1u;
        let weight = weights[W_OUT + wu * CHANNELS + c];
        sum0 += gated[0u + wu] * weight;
        sum1 += gated[128u + wu] * weight;
      }
      {
        let wu = w + 2u;
        let weight = weights[W_OUT + wu * CHANNELS + c];
        sum0 += gated[0u + wu] * weight;
        sum1 += gated[128u + wu] * weight;
      }
      {
        let wu = w + 3u;
        let weight = weights[W_OUT + wu * CHANNELS + c];
        sum0 += gated[0u + wu] * weight;
        sum1 += gated[128u + wu] * weight;
      }
      {
        let wu = w + 4u;
        let weight = weights[W_OUT + wu * CHANNELS + c];
        sum0 += gated[0u + wu] * weight;
        sum1 += gated[128u + wu] * weight;
      }
      {
        let wu = w + 5u;
        let weight = weights[W_OUT + wu * CHANNELS + c];
        sum0 += gated[0u + wu] * weight;
        sum1 += gated[128u + wu] * weight;
      }
      {
        let wu = w + 6u;
        let weight = weights[W_OUT + wu * CHANNELS + c];
        sum0 += gated[0u + wu] * weight;
        sum1 += gated[128u + wu] * weight;
      }
      {
        let wu = w + 7u;
        let weight = weights[W_OUT + wu * CHANNELS + c];
        sum0 += gated[0u + wu] * weight;
        sum1 += gated[128u + wu] * weight;
      }
    }

    if (valid_0) {
      add_pair(dst_base_0 + c, sum0.x);
    }
    if (valid_1) {
      add_pair(dst_base_1 + c, sum0.y);
    }
    if (valid_2) {
      add_pair(dst_base_2 + c, sum0.z);
    }
    if (valid_3) {
      add_pair(dst_base_3 + c, sum0.w);
    }
    if (valid_4) {
      add_pair(dst_base_4 + c, sum1.x);
    }
    if (valid_5) {
      add_pair(dst_base_5 + c, sum1.y);
    }
    if (valid_6) {
      add_pair(dst_base_6 + c, sum1.z);
    }
    if (valid_7) {
      add_pair(dst_base_7 + c, sum1.w);
    }
  }
}