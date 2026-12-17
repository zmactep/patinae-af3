const ROWS: u32 = (__DEPTH__u * __N__u);
const C_M: u32 = 64u;
const C_OUTER: u32 = 32u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;
const W_SCALE: u32 = 0u;
const W_OFFSET: u32 = 64u;
const W_LEFT: u32 = 128u;
const W_RIGHT: u32 = 2176u;

@group(0) @binding(0) var<storage, read> msa: array<f32>;
@group(0) @binding(1) var<storage, read> msa_mask: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> left: array<f32>;
@group(0) @binding(4) var<storage, read_write> right: array<f32>;

const PROJECT_ROWS: u32 = 4u;
var<workgroup> normalized_rows: array<f32, 256>;
var<workgroup> row_mean: array<f32, 4>;
var<workgroup> row_inverse_std: array<f32, 4>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let first = (group.x + group.y * GRID_WIDTH) * PROJECT_ROWS;
  if (first >= ROWS) { return; }
  for (var c = lane; c < C_M; c += 64u) {
    let row_in_0 = first + 0u;
    normalized_rows[0u + c] = select(0.0, msa[min(row_in_0, ROWS - 1u) * C_M + c], row_in_0 < ROWS);
    let row_in_1 = first + 1u;
    normalized_rows[64u + c] = select(0.0, msa[min(row_in_1, ROWS - 1u) * C_M + c], row_in_1 < ROWS);
    let row_in_2 = first + 2u;
    normalized_rows[128u + c] = select(0.0, msa[min(row_in_2, ROWS - 1u) * C_M + c], row_in_2 < ROWS);
    let row_in_3 = first + 3u;
    normalized_rows[192u + c] = select(0.0, msa[min(row_in_3, ROWS - 1u) * C_M + c], row_in_3 < ROWS);
  }
  workgroupBarrier();
  if (lane < PROJECT_ROWS) {
    let base = lane * C_M;
    var total = 0.0;
    var squares = 0.0;
    for (var c = 0u; c < C_M; c += 1u) {
      let value = normalized_rows[base + c];
      total += value;
      squares += value * value;
    }
    let mean = total / f32(C_M);
    let variance = squares / f32(C_M) - mean * mean;
    row_mean[lane] = mean;
    row_inverse_std[lane] = inverseSqrt(variance + EPSILON);
  }
  workgroupBarrier();
  for (var at = lane; at < PROJECT_ROWS * C_M; at += 64u) {
    let r = at / C_M;
    let c = at % C_M;
    normalized_rows[at] = (normalized_rows[at] - row_mean[r]) * row_inverse_std[r]
      * weights[W_SCALE + c] + weights[W_OFFSET + c];
  }
  workgroupBarrier();
  for (var e = lane; e < 2u * C_OUTER; e += 64u) {
    let right_side = e >= C_OUTER;
    let o = e % C_OUTER;
    let w_base = select(W_LEFT, W_RIGHT, right_side);
    var total_0 = 0.0;
    var total_1 = 0.0;
    var total_2 = 0.0;
    var total_3 = 0.0;
    for (var c = 0u; c < C_M; c += 1u) {
      let w = weights[w_base + c * C_OUTER + o];
      total_0 += normalized_rows[0u + c] * w;
      total_1 += normalized_rows[64u + c] * w;
      total_2 += normalized_rows[128u + c] * w;
      total_3 += normalized_rows[192u + c] * w;
    }

    if (first + 0u < ROWS) {
      let row_0 = first + 0u;
      let val_0 = msa_mask[row_0] * (total_0);
      if (right_side) { right[row_0 * C_OUTER + o] = val_0; }
      else { left[row_0 * C_OUTER + o] = val_0; }
    }
    if (first + 1u < ROWS) {
      let row_1 = first + 1u;
      let val_1 = msa_mask[row_1] * (total_1);
      if (right_side) { right[row_1 * C_OUTER + o] = val_1; }
      else { left[row_1 * C_OUTER + o] = val_1; }
    }
    if (first + 2u < ROWS) {
      let row_2 = first + 2u;
      let val_2 = msa_mask[row_2] * (total_2);
      if (right_side) { right[row_2 * C_OUTER + o] = val_2; }
      else { left[row_2 * C_OUTER + o] = val_2; }
    }
    if (first + 3u < ROWS) {
      let row_3 = first + 3u;
      let val_3 = msa_mask[row_3] * (total_3);
      if (right_side) { right[row_3 * C_OUTER + o] = val_3; }
      else { left[row_3 * C_OUTER + o] = val_3; }
    }
  }
}
