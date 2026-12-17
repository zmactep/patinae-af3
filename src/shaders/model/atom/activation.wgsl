const QUERY_ROWS: u32 = __Q__u;
const C: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
const P_atomPositionsToFeatures: u32 = 57376u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const G_TA_IDX: u32 = 0u;
const G_TA_MASK: u32 = __Q__u;

@group(0) @binding(0) var<storage, read> queries_cond: array<f32>;
@group(0) @binding(1) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<f32>;
@group(0) @binding(3) var<storage, read> gathers: array<i32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> act: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x + id.y * GRID_WIDTH * 64u;
  if (index >= QUERY_ROWS * C) { return; }
  let row = index / C;
  let c = index % C;
  let live = gathers[G_TA_MASK + row] != 0;
  let source = u32(max(gathers[G_TA_IDX + row], 0)) * 3u;
  var gathered = array<f32, 3>(0.0, 0.0, 0.0);
  if (live) {
    gathered[0] = positions[source];
    gathered[1] = positions[source + 1u];
    gathered[2] = positions[source + 2u];
  }

  let qm = queries_mask[row];
  var value = 0.0;
  for (var axis = 0u; axis < 3u; axis += 1u) {
    value += gathered[axis] * weights[P_atomPositionsToFeatures + axis * C + c];

  }
  act[index] = queries_cond[index] + value * qm;
}
