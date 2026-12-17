const TOKENS: u32 = __N__u;
const PAIRS: u32 = (__N__u * __N__u);
const C_Z: u32 = 128u;
const DGRAM_BINS: u32 = 39u;
const GRID_WIDTH: u32 = 32768u;

const LOWER = array<f32, 39>(10.5625, 20.25, 33.0625, 49, 68.0625, 90.25, 115.5625, 144, 175.5625, 210.25, 248.0625, 289, 333.0625, 380.25, 430.5625, 484, 540.5625, 600.25, 663.0625, 729, 798.0625, 870.25, 945.5625, 1024, 1105.5625, 1190.25, 1278.0625, 1369, 1463.0625, 1560.25, 1660.5625, 1764, 1870.5625, 1980.25, 2093.0625, 2209, 2328.0625, 2450.25, 2575.5625);
const W_DGRAM: u32 = 114432u;

@group(0) @binding(2) var<storage, read> left: array<f32>;
@group(0) @binding(3) var<storage, read> pseudo_beta: array<f32>;
@group(0) @binding(4) var<storage, read> pair_mask: array<f32>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read> right: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let row = group.x + group.y * GRID_WIDTH;
  if (row >= PAIRS) { return; }
  let local = local_id.x;
  let i = row / TOKENS;
  let j = row % TOKENS;

  var squared = 0.0;
  for (var axis = 0u; axis < 3u; axis += 1u) {
    let difference = pseudo_beta[i * 3u + axis] - pseudo_beta[j * 3u + axis];
    squared += difference * difference;
  }
  var bin = -1;
  for (var b = 0u; b < DGRAM_BINS; b += 1u) {

    var upper = 1.0e8;
    if (b + 1u < DGRAM_BINS) { upper = LOWER[b + 1u]; }
    if (squared > LOWER[b] && squared < upper) { bin = i32(b); }
  }
  let keep = pair_mask[row];

  let row_base = row * C_Z;
  let i_base = i * C_Z;
  let j_base = j * C_Z;
  for (var c = local; c < C_Z; c += 64u) {

    var value = load_pair(row_base + c) + left[j_base + c] + right[i_base + c];
    if (bin >= 0) {
      value += keep * weights[W_DGRAM + u32(bin) * C_Z + c];
    }

    store_pair(row_base + c, value);
  }
}
