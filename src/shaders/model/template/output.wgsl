const PAIRS: u32 = (__N__u * __N__u);
const QUERY_CHANNELS: u32 = 128u;
const CHANNELS: u32 = 64u;
const GRID_WIDTH: u32 = 32768u;

const TEMPLATE_SCALE: f32 = 0.24999999375000015;
const W_OUT: u32 = 15360u;

@group(0) @binding(2) var<storage, read> summed: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;

const OUT_ROWS: u32 = 4u;
var<workgroup> scaled_rows: array<f32, 256>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let first = (group.x + group.y * GRID_WIDTH) * OUT_ROWS;
  if (first >= PAIRS) { return; }
  for (var at = lane; at < OUT_ROWS * CHANNELS; at += 64u) {
    let row = first + at / CHANNELS;

    scaled_rows[at] = select(0.0,
      max(summed[min(row, PAIRS - 1u) * CHANNELS + at % CHANNELS] * TEMPLATE_SCALE, 0.0),
      row < PAIRS);
  }
  workgroupBarrier();
  for (var f = lane; f < QUERY_CHANNELS; f += 64u) {
    var values: array<f32, 4>;
    for (var r = 0u; r < OUT_ROWS; r += 1u) { values[r] = 0.0; }
    for (var c = 0u; c < CHANNELS; c += 1u) {
      let w = weights[W_OUT + c * QUERY_CHANNELS + f];
      for (var r = 0u; r < OUT_ROWS; r += 1u) {
        values[r] += scaled_rows[r * CHANNELS + c] * w;
      }
    }
    for (var r = 0u; r < OUT_ROWS; r += 1u) {
      let row = first + r;
      if (row < PAIRS) {
        let at = row * QUERY_CHANNELS + f;
        store_pair(at, load_pair(at) + values[r]);
      }
    }
  }
}
