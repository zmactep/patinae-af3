const SEQUENCES: u32 = __DEPTH__u;
const TOKENS: u32 = __N__u;
const C_M: u32 = 64u;
const DIMENSION: u32 = 8u;
const WIDTH: u32 = 64u;
const GRID_WIDTH: u32 = 32768u;
const W_OUT: u32 = 9600u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read> attention: array<f32>;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

const AVERAGE_ROWS: u32 = 8u;
const TILES: u32 = (__N__u + 7u) / 8u;
var<workgroup> gathered: array<f32, 512>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let tile = group.x + group.y * GRID_WIDTH;
  if (tile >= SEQUENCES * TILES) { return; }
  let local = local_id.x;
  let s = tile / TILES;
  let i0 = (tile % TILES) * AVERAGE_ROWS;

  for (var w = local; w < WIDTH; w += 64u) {
    let head = w / DIMENSION;
    let d = w % DIMENSION;
    var total: array<f32, 8>;
    for (var r = 0u; r < AVERAGE_ROWS; r += 1u) { total[r] = 0.0; }
    for (var j = 0u; j < TOKENS; j += 1u) {
      let value = values[(s * TOKENS + j) * WIDTH + head * DIMENSION + d];
      for (var r = 0u; r < AVERAGE_ROWS; r += 1u) {
        let i = min(i0 + r, TOKENS - 1u);
        total[r] += attention[(head * TOKENS + i) * TOKENS + j] * value;
      }
    }
    for (var r = 0u; r < AVERAGE_ROWS; r += 1u) {
      let row = s * TOKENS + min(i0 + r, TOKENS - 1u);
      gathered[r * WIDTH + w] = total[r] * logistic(gate[row * WIDTH + w]);
    }
  }
  workgroupBarrier();

  for (var c = local; c < C_M; c += 64u) {
    var total: array<f32, 8>;
    for (var r = 0u; r < AVERAGE_ROWS; r += 1u) { total[r] = 0.0; }
    for (var w = 0u; w < WIDTH; w += 1u) {
      let weight = weights[W_OUT + w * C_M + c];
      for (var r = 0u; r < AVERAGE_ROWS; r += 1u) { total[r] += gathered[r * WIDTH + w] * weight; }
    }
    for (var r = 0u; r < AVERAGE_ROWS; r += 1u) {
      if (i0 + r < TOKENS) { output[(s * TOKENS + i0 + r) * C_M + c] = total[r]; }
    }
  }
}
