const L: u32 = __N__u;
const CZ: u32 = 64u;
const CH: u32 = 64u;

const PAIRS: u32 = L * L;
const LINEAR_GRID_WIDTH: u32 = 32768u;

const EPSILON: f32 = 0.0000100000000;
const W_LAYERNORMOUTWEIGHT: u32 = 16768u;
const W_LAYERNORMOUTBIAS: u32 = 16832u;

fn logistic(value: f32) -> f32 {
  return 1.0 / (1.0 + exp(-value));
}

@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> normalized: array<f32>;

var<workgroup> tile: array<f32, 544>;
var<workgroup> partial_sum: array<f32, 64>;
var<workgroup> partial_squares: array<f32, 64>;
var<workgroup> row_mean: array<f32, 8>;
var<workgroup> row_inverse_std: array<f32, 8>;

const NORMALIZE_ROWS: u32 = 8u;
const LANES_PER_ROW: u32 = 8u;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let base_row = (group.x + group.y * LINEAR_GRID_WIDTH) * NORMALIZE_ROWS;
  if (base_row >= PAIRS) { return; }
  let local = local_id.x;

  let full_tile = base_row + NORMALIZE_ROWS <= PAIRS;
  if (full_tile) {
    for (var index = local; index < NORMALIZE_ROWS * CH; index += 64u) {
      let slot_of = index % NORMALIZE_ROWS;
      let channel = index / NORMALIZE_ROWS;
      let row = base_row + slot_of;
      tile[slot_of * 68u + channel] = source[channel * PAIRS + row];
    }
  } else {
    for (var index = local; index < NORMALIZE_ROWS * CH; index += 64u) {
      let slot_of = index % NORMALIZE_ROWS;
      let channel = index / NORMALIZE_ROWS;
      let row = base_row + slot_of;
      tile[slot_of * 68u + channel] = select(0.0, source[channel * PAIRS + row], row < PAIRS);
    }
  }
  workgroupBarrier();

  let slot = local / LANES_PER_ROW;
  let lane = local % LANES_PER_ROW;
  var total = 0.0;
  var squares = 0.0;
  for (var c = lane; c < CH; c += LANES_PER_ROW) {
    let value = tile[slot * 68u + c];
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
    let mean = row_total / f32(CH);
    let variance = row_squares / f32(CH) - mean * mean;
    row_mean[slot] = mean;
    row_inverse_std[slot] = inverseSqrt(variance + EPSILON);
  }
  workgroupBarrier();

  const PAIR_COUNT: u32 = 32u;
  for (var word = local; word < NORMALIZE_ROWS * PAIR_COUNT; word += 64u) {
    let slot_of = word / PAIR_COUNT;
    let row = base_row + slot_of;
    if (!full_tile && row >= PAIRS) { continue; }
    let channel = (word % PAIR_COUNT) * 2u;
    let index = slot_of * 68u + channel;
    let scaled = row_inverse_std[slot_of];
    let centre = row_mean[slot_of];
    let low = (tile[index] - centre) * scaled
      * weights[W_LAYERNORMOUTWEIGHT + channel]
      + weights[W_LAYERNORMOUTBIAS + channel];

    let high = (tile[index + 1u] - centre) * scaled
      * weights[W_LAYERNORMOUTWEIGHT + channel + 1u]
      + weights[W_LAYERNORMOUTBIAS + channel + 1u];
    let pair_word = row * PAIR_COUNT + (word % PAIR_COUNT);
    normalized[(pair_word) * 2u] = low;
normalized[(pair_word) * 2u + 1u] = high;
  }
}
