const QUERY_ROWS: u32 = __Q__u;
const C: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const G_TA_IDX: u32 = 0u;
const G_TA_MASK: u32 = __Q__u;
const G_TQ_IDX: u32 = 2u * __Q__u;
const G_TQ_MASK: u32 = 3u * __Q__u;

@group(0) @binding(0) var<storage, read> conditioning: array<f32>;
@group(0) @binding(1) var<storage, read> atom_mask: array<f32>;
@group(0) @binding(2) var<storage, read> gathers: array<i32>;
@group(0) @binding(3) var<storage, read> trunk_projected: array<f32>;
@group(0) @binding(4) var<storage, read_write> queries_cond: array<f32>;
@group(0) @binding(5) var<storage, read_write> queries_mask: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x + id.y * GRID_WIDTH * 64u;
  if (index >= QUERY_ROWS * C) { return; }
  let row = index / C;
  let c = index % C;
  let atom_live = gathers[G_TA_MASK + row] != 0;
  let atom_from = u32(max(gathers[G_TA_IDX + row], 0));
  let token_live = gathers[G_TQ_MASK + row] != 0;
  let token_from = u32(max(gathers[G_TQ_IDX + row], 0));

  var mask_value = 0.0;
  if (atom_live) { mask_value = atom_mask[atom_from]; }
  if (c == 0u) { queries_mask[row] = mask_value; }

  var value = 0.0;
  if (atom_live) { value = conditioning[atom_from * C + c]; }

  if (token_live) { value += trunk_projected[token_from * C + c]; }

  queries_cond[index] = value * mask_value;
}
