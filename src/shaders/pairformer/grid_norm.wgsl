
const CHANNELS: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;
const W_NORM_SCALE: u32 = 0u;
const W_NORM_OFFSET: u32 = 128u;
// ...as a vec4 index, which is why the packed offset must be a multiple of 4.



fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

const NORMALIZE_ROWS: u32 = 8u;
const LANES_PER_ROW: u32 = 8u;
@group(0) @binding(0) var<storage, read> pair: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> normalized: array<f32>;


var<workgroup> tile: array<f32, 8 * 128>;
var<workgroup> partial_sum: array<f32, 64>;
var<workgroup> partial_squares: array<f32, 64>;
var<workgroup> row_mean: array<f32, 8>;
var<workgroup> row_inverse_std: array<f32, 8>;

@group(0) @binding(3) var<uniform> region: vec4<u32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let base_row = (group.x + group.y * GRID_WIDTH) * NORMALIZE_ROWS;
  if (base_row >= region.y) { return; }
  let local = local_id.x;

  // Repeat the last valid row to fill inactive slots. Reductions are
  // independent per row and stores skip those slots.
  let full_tile = base_row + NORMALIZE_ROWS <= region.y;
  if (full_tile) {
    let base_idx = base_row * CHANNELS;
    for (var index = local; index < NORMALIZE_ROWS * CHANNELS; index += 64u) {
      tile[index] = pair[base_idx + index];
    }
  } else {
    for (var index = local; index < NORMALIZE_ROWS * CHANNELS; index += 64u) {
      let row = base_row + index / CHANNELS;
      tile[index] = pair[min(row, region.y - 1u) * CHANNELS + index % CHANNELS];
    }
  }
  workgroupBarrier();

  let slot = local / LANES_PER_ROW;
  let lane = local % LANES_PER_ROW;
  var total = 0.0;
  var squares = 0.0;
  for (var c = lane; c < CHANNELS; c += LANES_PER_ROW) {
    let value = tile[slot * CHANNELS + c];
    total += value;
    squares += value * value;
  }
  partial_sum[local] = total;
  partial_squares[local] = squares;
  workgroupBarrier();
  if (lane == 0u) {
    var row_total = 0.0;
    var row_squares = 0.0;
    for (var l = 0u; l < LANES_PER_ROW; l += 1u) {
      row_total += partial_sum[slot * LANES_PER_ROW + l];
      row_squares += partial_squares[slot * LANES_PER_ROW + l];
    }
    let mean = row_total / f32(CHANNELS);
    let variance = row_squares / f32(CHANNELS) - mean * mean;
    row_mean[slot] = mean;
    row_inverse_std[slot] = inverseSqrt(variance + EPSILON);
  }
  workgroupBarrier();

  // A lane owns a PAIR of channels, so it owns the whole word they share; see
  // webgpu/runtime/storage.js. CHANNELS is 128 here and even in every dialect.
  const PAIR_COUNT: u32 = CHANNELS / 2u;
  for (var col_word = local; col_word < PAIR_COUNT; col_word += 64u) {
    let c = col_word * 2u;
    let w_scale_0 = weights[W_NORM_SCALE + c];
    let w_scale_1 = weights[W_NORM_SCALE + c + 1u];
    let w_offset_0 = weights[W_NORM_OFFSET + c];
    let w_offset_1 = weights[W_NORM_OFFSET + c + 1u];
    for (var slot_of = 0u; slot_of < NORMALIZE_ROWS; slot_of += 1u) {
      let row = base_row + slot_of;
      if (!full_tile && row >= region.y) { break; }
      let index = slot_of * CHANNELS + c;
      let centre = row_mean[slot_of];
      let scaled = row_inverse_std[slot_of];
      let low = (tile[index] - centre) * scaled * w_scale_0 + w_offset_0;
      let high = (tile[index + 1u] - centre) * scaled * w_scale_1 + w_offset_1;
      let pair_word = row * PAIR_COUNT + col_word;
      normalized[(pair_word) * 2u] = low;
normalized[(pair_word) * 2u + 1u] = high;
    }
  }
}