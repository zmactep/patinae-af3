// One workgroup owns a row. All lanes finish reading the recycled row
// into workgroup memory before replacing their own elements.
const TOKENS: u32 = __N__u;
const C_Z: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;
const MAX_RELATIVE_IDX: i32 = 32;
const MAX_RELATIVE_CHAIN: i32 = 2;
const POSITION_BINS: u32 = 66u;
const W_PREV_SCALE: u32 = 114432u;
const W_PREV_OFFSET: u32 = 114560u;
const W_PREV: u32 = 114688u;
const W_POSITION: u32 = 131072u;
const W_BOND: u32 = 499520u;

fn clamp_bin(value: i32, high: i32) -> i32 { return min(max(value, 0), high); }

@group(0) @binding(2) var<storage, read> left: array<f32>;
@group(0) @binding(3) var<storage, read> right: array<f32>;
@group(0) @binding(4) var<storage, read> features: array<i32>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read> bonds: array<f32>;
@group(0) @binding(7) var<uniform> row_range: vec4<u32>;

fn residue_index(t: u32) -> i32 { return features[t]; }
fn token_index(t: u32) -> i32 { return features[TOKENS + t]; }
fn asym_id(t: u32) -> i32 { return features[2u * TOKENS + t]; }
fn entity_id(t: u32) -> i32 { return features[3u * TOKENS + t]; }
fn sym_id(t: u32) -> i32 { return features[4u * TOKENS + t]; }

var<workgroup> normalized: array<f32, 128>;
var<workgroup> reduce_a: array<f32, 64>;
var<workgroup> reduce_b: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let row = row_range.x + group.x + group.y * GRID_WIDTH;
  if (row >= row_range.y) { return; }
  let local = local_id.x;
  let i = row / TOKENS;
  let j = row % TOKENS;
  let base = row * C_Z;

  var total = 0.0;
  var squares = 0.0;
  for (var c = local; c < C_Z; c += 64u) {
    let value = load_pair(base + c);
    total += value;
    squares += value * value;
  }
  reduce_a[local] = total;
  reduce_b[local] = squares;
  workgroupBarrier();
  if (local < 32u) { reduce_a[local] += reduce_a[local + 32u]; reduce_b[local] += reduce_b[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_a[local] += reduce_a[local + 16u]; reduce_b[local] += reduce_b[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_a[local] += reduce_a[local + 8u]; reduce_b[local] += reduce_b[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_a[local] += reduce_a[local + 4u]; reduce_b[local] += reduce_b[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_a[local] += reduce_a[local + 2u]; reduce_b[local] += reduce_b[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_a[local] += reduce_a[local + 1u]; reduce_b[local] += reduce_b[local + 1u]; }
  workgroupBarrier();
  let mean = reduce_a[0] / f32(C_Z);
  let variance = reduce_b[0] / f32(C_Z) - mean * mean;
  let inverse_std = inverseSqrt(variance + EPSILON);
  workgroupBarrier();
  for (var c = local; c < C_Z; c += 64u) {
    normalized[c] = (load_pair(base + c) - mean) * inverse_std * weights[W_PREV_SCALE + c]
      + weights[W_PREV_OFFSET + c];
  }
  workgroupBarrier();

  let same_chain = asym_id(i) == asym_id(j);
  let same_entity = entity_id(i) == entity_id(j);
  var bin_a = u32(2 * MAX_RELATIVE_IDX + 1);
  if (same_chain) {
    bin_a = u32(clamp_bin(residue_index(i) - residue_index(j) + MAX_RELATIVE_IDX,
                          2 * MAX_RELATIVE_IDX));
  }
  var bin_b = u32(2 * MAX_RELATIVE_IDX + 1);
  if (same_chain && residue_index(i) == residue_index(j)) {
    bin_b = u32(clamp_bin(token_index(i) - token_index(j) + MAX_RELATIVE_IDX,
                          2 * MAX_RELATIVE_IDX));
  }
  var bin_c = u32(2 * MAX_RELATIVE_CHAIN + 1);
  if (same_entity) {
    bin_c = u32(clamp_bin(sym_id(i) - sym_id(j) + MAX_RELATIVE_CHAIN,
                          2 * MAX_RELATIVE_CHAIN));
  }
  let row_a = W_POSITION + bin_a * C_Z;
  let row_b = W_POSITION + (POSITION_BINS + bin_b) * C_Z;
  let row_entity = W_POSITION + POSITION_BINS * 2u * C_Z;
  let row_c = W_POSITION + (POSITION_BINS * 2u + 1u + bin_c) * C_Z;
  var entity_flag = 0.0;
  if (same_entity) { entity_flag = 1.0; }

  var recycled_0 = 0.0;
  var recycled_1 = 0.0;
  for (var k = 0u; k < C_Z; k += 1u) {
    let nk = normalized[k];
    let w_row = W_PREV + k * C_Z + local;
    recycled_0 += nk * weights[w_row + 0u];
    recycled_1 += nk * weights[w_row + 64u];
  }
  let bond_val = bonds[row];

  {
    let c = local + 0u;
    let relative_total = weights[row_a + c] + weights[row_b + c]
      + entity_flag * weights[row_entity + c] + weights[row_c + c];
    store_pair(base + c, left[i * C_Z + c] + right[j * C_Z + c] + recycled_0 + relative_total
      + bond_val * weights[W_BOND + c]);
  }
  {
    let c = local + 64u;
    let relative_total = weights[row_a + c] + weights[row_b + c]
      + entity_flag * weights[row_entity + c] + weights[row_c + c];
    store_pair(base + c, left[i * C_Z + c] + right[j * C_Z + c] + recycled_1 + relative_total
      + bond_val * weights[W_BOND + c]);
  }
}
