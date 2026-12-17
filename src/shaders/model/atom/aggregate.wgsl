const TOKENS: u32 = __N__u;
const DENSE: u32 = 24u;
const C: u32 = 128u;
const C_TOKEN: u32 = 768u;
const GRID_WIDTH: u32 = 32768u;
const P_projectAtomFeaturesForAggr: u32 = 57760u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const G_QTA_IDX: u32 = 4u * (__Q__u + __KR__u);
const G_QTA_MASK: u32 = 4u * (__Q__u + __KR__u) + 24u * __N__u;

@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(2) var<storage, read> gathers: array<i32>;
@group(0) @binding(3) var<storage, read> atom_mask: array<f32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> token_act: array<f32>;

var<workgroup> staged_atom: array<f32, 128>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let group_idx = group.x + group.y * GRID_WIDTH;
  let local = local_id.x;
  let token = group_idx / 12u;
  let col_group = group_idx % 12u;
  let valid = token < TOKENS;
  let valid_tok = min(token, TOKENS - 1u);
  let c = col_group * 64u + local;

  var count = 0.0;
  var total = 0.0;
  for (var atom = 0u; atom < DENSE; atom += 1u) {
    let dense_slot = valid_tok * DENSE + atom;
    let am = select(0.0, atom_mask[dense_slot], valid);
    count += am;
    let live = am != 0.0 && gathers[G_QTA_MASK + dense_slot] != 0;
    var qm = 0.0;
    if (live) {
      let source = u32(max(gathers[G_QTA_IDX + dense_slot], 0));
      qm = queries_mask[source];
      let s_base = source * C;
      for (var d = local; d < C; d += 64u) {
        staged_atom[d] = act[s_base + d];
      }
    }
    workgroupBarrier();
    if (live) {
      var value = 0.0;
      for (var d = 0u; d < C; d += 1u) {
        value += staged_atom[d] * qm
          * weights[P_projectAtomFeaturesForAggr + d * C_TOKEN + c];
      }
      total += relu(value);
    }
    workgroupBarrier();
  }
  if (!valid) { return; }
  var scaled = 0.0;
  if (count > 0.0) { scaled = total / count; }
  token_act[token * C_TOKEN + c] = scaled;
}
