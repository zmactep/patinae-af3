const DENSE: u32 = 24u;
const QUERY_ROWS: u32 = __Q__u;
const C: u32 = 128u;
const C_TOKEN: u32 = 768u;
const GRID_WIDTH: u32 = 32768u;
const P_projectTokenFeaturesForBroadcast: u32 = 208u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const G_TA_IDX: u32 = 0u;
const G_TA_MASK: u32 = __Q__u;

@group(0) @binding(0) var<storage, read> token_act: array<f32>;
@group(0) @binding(1) var<storage, read> skip: array<f32>;
@group(0) @binding(2) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(3) var<storage, read> gathers: array<i32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> act: array<f32>;

var<workgroup> staged_tok: array<f32, 768>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let row = group.x + group.y * GRID_WIDTH;
  let c = local_id.x;
  let valid = row < QUERY_ROWS;
  var live = false;
  var token = 0u;
  if (valid) {
    live = gathers[G_TA_MASK + row] != 0;
    let slot = u32(max(gathers[G_TA_IDX + row], 0));
    token = slot / DENSE;
  }
  if (live) {
    let tBase = token * C_TOKEN;
    for (var d = c; d < C_TOKEN; d += C) {
      staged_tok[d] = token_act[tBase + d];
    }
  }
  workgroupBarrier();
  if (!valid) { return; }

  var value = 0.0;
  if (live) {
    for (var d = 0u; d < C_TOKEN; d += 1u) {
      value += staged_tok[d]
        * weights[P_projectTokenFeaturesForBroadcast + d * C + c];
    }
  }
  act[row * C + c] = (value + skip[row * C + c]) * queries_mask[row];
}
