
const L: u32 = __TOKENS__u;
const CZ: u32 = 128u;
const CH: u32 = 128u;
// 🔴 THE NORMALISED BUFFERS ARE STORED IN PAIRS, SO THEIR ROW STRIDE ROUNDS UP.
// A lane owns both channels of a word, which is what lets one shader serve the
// packed f16 store and the f32 one; an ODD channel count has a half-used last
// word, and the row stride is the rounded-up count and not the count. Reading
// them at row * CZ instead cost the OpenFold fixture - cZ 7 - its last
// channel AND aligned every row one channel early: 8.26e-2 against a 1e-5
// bound, on a kernel three AlphaFold fixtures at cZ 128 passed. Every shipped
// width is even, where these are equal and the shader is unchanged.
const PAIRS: u32 = L * L;
const LINEAR_GRID_WIDTH: u32 = 32768u;
// 🔴 THE PROJECTIONS' OWN, BECAUSE IT HAS TO BE FORCEABLE. Exceeding 65535 row
// tiles needs about 1450 residues, and the contraction is O(n^3) - no CPU
// reference can follow a differential at that size, so the z path could only
// ever be checked by folding a real 1500-mer and hoping. Lowering this instead
// puts group.z > 0 at 68 residues, where the reference is a few milliseconds.
const EPSILON: f32 = 0.0000100000000;
const W_LAYERNORMOUTWEIGHT: u32 = 66304u;
const W_LAYERNORMOUTBIAS: u32 = 66432u;

fn logistic(value: f32) -> f32 {
  return 1.0 / (1.0 + exp(-value));
}

@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> normalized: array<f32>;


// ...READS CHANNEL-MAJOR AND WRITES CHANNEL-MINOR, because this is where the
// two layouts meet: the contraction upstream wants h slowest, and
// projectOutput downstream reads a row's channels contiguously. Doing the
// transpose in a pass that already touches every element once is free next to
// a dedicated one, and staging it through workgroup memory is what lets BOTH
// sides be read and written along their own major axis.

var<workgroup> tile: array<f32, 1056>;
var<workgroup> partial_sum: array<f32, 64>;
var<workgroup> partial_squares: array<f32, 64>;
var<workgroup> row_mean: array<f32, 8>;
var<workgroup> row_inverse_std: array<f32, 8>;

const NORMALIZE_ROWS: u32 = 8u;
const LANES_PER_ROW: u32 = 8u;

@group(0) @binding(6) var<uniform> region: vec4<u32>;

@group(0) @binding(3) var<storage, read> plane1: array<f32>;
@group(0) @binding(4) var<storage, read> plane2: array<f32>;
@group(0) @binding(5) var<storage, read> plane3: array<f32>;

fn load_plane(c: u32, row: u32) -> f32 {
  if (__PAGES__u == 1u) { return source[c * PAIRS + row]; }
  let i = (c % 32u) * PAIRS + row;
  switch c / 32u {
    case 1u: { return plane1[i]; }
    case 2u: { return plane2[i]; }
    case 3u: { return plane3[i]; }
    default: { return source[i]; }
  }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let base_row = (group.x + group.y * LINEAR_GRID_WIDTH) * NORMALIZE_ROWS;
  if (base_row >= region.y) { return; }
  let local = local_id.x;

  // 🔴 THE TAIL IS ZEROED, NOT SKIPPED. PAIRS is rarely a multiple of the tile
  // and the reduction below runs over the whole staged block.
  // 🔴 THE LOAD WALKS THE SOURCE'S OWN MAJOR AXIS. The input pass reads a
  // channel-MINOR tensor, so a flat index makes consecutive lanes consecutive
  // channels of one row; the hidden pass reads the contraction's channel-MAJOR
  // output, where consecutive lanes have to be consecutive ROWS or every lane
  // pulls its own cache line again. Either way the tile lands as
  // [slot][channel] and everything below is the same.
  let full_tile = base_row + NORMALIZE_ROWS <= region.y;
  if (full_tile) {
    for (var index = local; index < NORMALIZE_ROWS * CH; index += 64u) {
      let slot_of = index % NORMALIZE_ROWS;
      let channel = index / NORMALIZE_ROWS;
      let row = base_row + slot_of;
      tile[slot_of * 132u + channel] = load_plane(channel, region.z + min(row, region.y - 1u));
    }
  } else {
    for (var index = local; index < NORMALIZE_ROWS * CH; index += 64u) {
      let slot_of = index % NORMALIZE_ROWS;
      let channel = index / NORMALIZE_ROWS;
      let row = base_row + slot_of;
      tile[slot_of * 132u + channel] = select(0.0, load_plane(channel, region.z + min(row, region.y - 1u)), row < region.y);
    }
  }
  workgroupBarrier();

  let slot = local / LANES_PER_ROW;
  let lane = local % LANES_PER_ROW;
  var total = 0.0;
  var squares = 0.0;
  for (var c = lane; c < CH; c += LANES_PER_ROW) {
    let value = tile[slot * 132u + c];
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

  // A lane owns a PAIR of channels, so it owns the whole word they share - and
  // an ODD count leaves the last word half used rather than dropping it. The
  // comment here used to say the count was even in every caller and call the
  // loop the assertion; a WGSL loop asserts nothing, and at cZ 7 this wrote
  // three words a row where the readers expected four.
  const PAIR_COUNT: u32 = 64u;
  for (var col_word = local; col_word < PAIR_COUNT; col_word += 64u) {
    let channel = col_word * 2u;
    let w_scale_0 = weights[W_LAYERNORMOUTWEIGHT + channel];
    let w_scale_1 = weights[W_LAYERNORMOUTWEIGHT + channel + 1u];
    let w_offset_0 = weights[W_LAYERNORMOUTBIAS + channel];
    let w_offset_1 = weights[W_LAYERNORMOUTBIAS + channel + 1u];
    for (var slot_of = 0u; slot_of < NORMALIZE_ROWS; slot_of += 1u) {
      let row = base_row + slot_of;
      if (!full_tile && row >= region.y) { break; }
      let index = slot_of * 132u + channel;
      let scaled = row_inverse_std[slot_of];
      let centre = row_mean[slot_of];
      let low = (tile[index] - centre) * scaled * w_scale_0 + w_offset_0;
      let high = (tile[index + 1u] - centre) * scaled * w_scale_1 + w_offset_1;
      let pair_word = row * PAIR_COUNT + col_word;
      normalized[(pair_word) * 2u] = low;
normalized[(pair_word) * 2u + 1u] = high;
    }
  }
}