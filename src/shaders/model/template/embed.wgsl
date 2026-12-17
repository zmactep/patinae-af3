const TOKENS: u32 = __N__u;
const PAIRS: u32 = (__N__u * __N__u);
const QUERY_CHANNELS: u32 = 128u;
const CHANNELS: u32 = 64u;
const RESTYPES: u32 = 31u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;

const W_QUERY_SCALE: u32 = 0u;
const W_QUERY_OFFSET: u32 = 128u;
const W_EMBED8: u32 = 256u;
const W_EMBED2: u32 = 8448u;
const W_EMBED3: u32 = 10432u;
const W_EMBED0: u32 = 12416u;
const W_EMBED1: u32 = 14912u;
const W_EMBED4: u32 = 14976u;
const W_EMBED5: u32 = 15040u;
const W_EMBED6: u32 = 15104u;
const W_EMBED7: u32 = 15168u;
const GEOMETRY_STRIDE: u32 = 6u;

@group(0) @binding(2) var<storage, read> aatype: array<i32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> act: array<f32>;

@group(0) @binding(5) var<storage, read> geometry: array<f32>;

const EMBED_ROWS: u32 = 4u;
var<workgroup> normalized_rows: array<f32, 512>;
fn stage_rows(first: u32, lane: u32) {
  for (var at = lane; at < EMBED_ROWS * QUERY_CHANNELS; at += 64u) {
    let row = first + at / QUERY_CHANNELS;
    normalized_rows[at] = select(0.0, load_pair(min(row, PAIRS - 1u) * QUERY_CHANNELS
                                          + at % QUERY_CHANNELS), row < PAIRS);
  }
  workgroupBarrier();
  var mean = 0.0;
  var inverse_std = 0.0;
  if (lane < EMBED_ROWS) {
    let base = lane * QUERY_CHANNELS;
    var total = 0.0;
    var squares = 0.0;
    for (var c = 0u; c < QUERY_CHANNELS; c += 1u) {
      let value = normalized_rows[base + c];
      total += value;
      squares += value * value;
    }
    mean = total / f32(QUERY_CHANNELS);
    let variance = squares / f32(QUERY_CHANNELS) - mean * mean;
    inverse_std = inverseSqrt(variance + EPSILON);
    row_mean[lane] = mean;
    row_inverse_std[lane] = inverse_std;
  }
  workgroupBarrier();
  for (var at = lane; at < EMBED_ROWS * QUERY_CHANNELS; at += 64u) {
    let r = at / QUERY_CHANNELS;
    let c = at % QUERY_CHANNELS;
    normalized_rows[at] = (normalized_rows[at] - row_mean[r]) * row_inverse_std[r]
      * weights[W_QUERY_SCALE + c] + weights[W_QUERY_OFFSET + c];
  }
  workgroupBarrier();
}
var<workgroup> row_mean: array<f32, 4>;
var<workgroup> row_inverse_std: array<f32, 4>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let first = (group.x + group.y * GRID_WIDTH) * EMBED_ROWS;
  if (first >= PAIRS) { return; }
  stage_rows(first, lane);
  for (var e = lane; e < CHANNELS; e += 64u) {

    var values: array<f32, 4>;
    for (var r = 0u; r < EMBED_ROWS; r += 1u) { values[r] = 0.0; }
    for (var c = 0u; c < QUERY_CHANNELS; c += 1u) {
      let w = weights[W_EMBED8 + c * CHANNELS + e];
      for (var r = 0u; r < EMBED_ROWS; r += 1u) {
        values[r] += normalized_rows[r * QUERY_CHANNELS + c] * w;
      }
    }
    let w1 = weights[W_EMBED1 + e];
    let w4 = weights[W_EMBED4 + e];
    let w5 = weights[W_EMBED5 + e];
    let w6 = weights[W_EMBED6 + e];
    let w7 = weights[W_EMBED7 + e];
    for (var r = 0u; r < EMBED_ROWS; r += 1u) {
      let row = first + r;
      if (row >= PAIRS) { break; }
      let i = row / TOKENS;
      let j = row % TOKENS;
      var value = values[r];

      let code_row = aatype[j];
      let code_column = aatype[i];
      if (code_row >= 0 && u32(code_row) < RESTYPES) {
        value += weights[W_EMBED2 + u32(code_row) * CHANNELS + e];
      }
      if (code_column >= 0 && u32(code_column) < RESTYPES) {
        value += weights[W_EMBED3 + u32(code_column) * CHANNELS + e];
      }

      let g = row * GEOMETRY_STRIDE;
      let bin = u32(geometry[g]);
      if (bin > 0u) {
        value += weights[W_EMBED0 + (bin - 1u) * CHANNELS + e];
      }
      value += geometry[g + 1u] * w1;
      value += geometry[g + 2u] * w4;
      value += geometry[g + 3u] * w5;
      value += geometry[g + 4u] * w6;
      value += geometry[g + 5u] * w7;

      act[row * CHANNELS + e] = value;
    }
  }
}
