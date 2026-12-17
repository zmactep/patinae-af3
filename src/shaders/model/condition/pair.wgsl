const TOKENS: u32 = __N__u;
const C_PAIR: u32 = 128u;
const WIDTH: u32 = 267u;
const RELATIVE_WIDTH: u32 = 139u;
const POSITION_BINS: u32 = 66u;
const MAX_RELATIVE_IDX: i32 = 32;
const MAX_RELATIVE_CHAIN: i32 = 2;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 1.0e-5;

@group(0) @binding(2) var<storage, read> features: array<i32>;
@group(0) @binding(3) var<storage, read> scale: array<f32>;
@group(0) @binding(4) var<storage, read> projection: array<f32>;

@group(0) @binding(5) var<storage, read> column_sums: array<f32>;
@group(0) @binding(6) var<storage, read_write> pair: array<f32>;
@group(0) @binding(7) var<uniform> row_range: vec2<u32>;

fn residue_index(t: u32) -> i32 { return features[t]; }
fn token_index(t: u32) -> i32 { return features[TOKENS + t]; }
fn asym_id(t: u32) -> i32 { return features[2u * TOKENS + t]; }
fn entity_id(t: u32) -> i32 { return features[3u * TOKENS + t]; }
fn sym_id(t: u32) -> i32 { return features[4u * TOKENS + t]; }
fn clamp_bin(value: i32, high: i32) -> i32 { return min(max(value, 0), high); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = row_range.x + id.x + id.y * GRID_WIDTH * 64u;
  if (row >= row_range.y) { return; }
  let i = row / TOKENS;
  let j = row % TOKENS;
  let base = row * C_PAIR;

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
  var count = 3.0;
  if (same_entity) { count = 4.0; }

  var norm_pair: array<f32, C_PAIR>;
  var total = count;
  for (var c = 0u; c < C_PAIR; c += 1u) {
    let v = load_pair(base + c);
    norm_pair[c] = v;
    total += v;
  }
  let mean = total / f32(WIDTH);
  var variance = count * (1.0 - mean) * (1.0 - mean)
    + (f32(RELATIVE_WIDTH) - count) * mean * mean;
  for (var c = 0u; c < C_PAIR; c += 1u) {
    let d = norm_pair[c] - mean;
    variance += d * d;
  }
  let inverse_std = inverseSqrt(variance / f32(WIDTH) + EPSILON);
  for (var c = 0u; c < C_PAIR; c += 1u) {
    norm_pair[c] = (norm_pair[c] - mean) * inverse_std * scale[c]
      + scale[WIDTH + c];
  }

  let row_a = C_PAIR + bin_a;
  let row_b = C_PAIR + POSITION_BINS + bin_b;
  let row_entity = C_PAIR + POSITION_BINS * 2u;
  let row_c = C_PAIR + POSITION_BINS * 2u + 1u + bin_c;

  for (var out = 0u; out < C_PAIR; out += 1u) {
    var value = 0.0;
    for (var c = 0u; c < C_PAIR; c += 1u) {
      value += norm_pair[c] * projection[c * C_PAIR + out];
    }

    var gathered = scale[row_a] * projection[row_a * C_PAIR + out]
      + scale[row_b] * projection[row_b * C_PAIR + out]
      + scale[row_c] * projection[row_c * C_PAIR + out];
    if (same_entity) {
      gathered += scale[row_entity] * projection[row_entity * C_PAIR + out];
    }
    value += inverse_std * (gathered - mean * column_sums[out])
      + column_sums[C_PAIR + out];
    pair[(row - row_range.x) * C_PAIR + out] = value;
  }
}
