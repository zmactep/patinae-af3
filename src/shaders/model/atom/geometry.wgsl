const TOKENS: u32 = __N__u;
const QUERIES: u32 = 32u;
const KEYS: u32 = __K__u;
const PAIR_ROWS: u32 = __Q__u * __K__u;
const C: u32 = 128u;
const C_PAIR: u32 = 16u;
const GRID_WIDTH: u32 = 32768u;
const P_singleToPairCondRow: u32 = 0u;
const P_singleToPairCondCol: u32 = 2048u;
const P_embedPairOffsets: u32 = 4096u;
const P_embedPairDistances: u32 = 4144u;
const P_embedPairOffsetsValid: u32 = 4160u;
const P_pairMlp1: u32 = 4176u;
const P_pairMlp2: u32 = 4432u;
const P_pairMlp3: u32 = 4688u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const G_TQ_IDX: u32 = 2u * __Q__u;
const G_TQ_MASK: u32 = 3u * __Q__u;
const G_TK_IDX: u32 = 4u * __Q__u + 2u * __KR__u;
const G_TK_MASK: u32 = 4u * __Q__u + 3u * __KR__u;
const G_QSPACE: u32 = 4u * (__Q__u + __KR__u) + 48u * __N__u;
const G_KSPACE: u32 = 5u * __Q__u + 4u * __KR__u + 48u * __N__u;

@group(0) @binding(0) var<storage, read> queries_cond: array<f32>;
@group(0) @binding(1) var<storage, read> keys_cond: array<f32>;
@group(0) @binding(2) var<storage, read> queries_ref: array<f32>;
@group(0) @binding(3) var<storage, read> keys_ref: array<f32>;
@group(0) @binding(4) var<storage, read> gathers: array<i32>;
@group(0) @binding(5) var<storage, read> trunk_pair: array<f32>;
@group(0) @binding(6) var<storage, read> weights: array<f32>;
@group(0) @binding(7) var<storage, read_write> pair: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x + id.y * GRID_WIDTH * 64u;
  if (row >= PAIR_ROWS) { return; }
  let key = row % KEYS;
  let query_index = row / KEYS;
  let subset = query_index / QUERIES;
  let key_index = subset * KEYS + key;

  var valid = 0.0;
  if (gathers[G_QSPACE + query_index] == gathers[G_KSPACE + key_index]) { valid = 1.0; }
  var offsets = array<f32, 3>(0.0, 0.0, 0.0);
  var squared = 0.0;
  for (var axis = 0u; axis < 3u; axis += 1u) {
    let d = queries_ref[query_index * 3u + axis] - keys_ref[key_index * 3u + axis];
    offsets[axis] = d;
    squared += d * d;
  }

  let use_trunk = gathers[G_TQ_MASK + query_index] != 0 && gathers[G_TK_MASK + key_index] != 0;
  var trunk_base = 0u;
  if (use_trunk) {
    trunk_base = (u32(max(gathers[G_TQ_IDX + query_index], 0)) * TOKENS
      + u32(max(gathers[G_TK_IDX + key_index], 0))) * C_PAIR;
  }

  var q_relu: array<f32, C>;
  var k_relu: array<f32, C>;
  for (var d = 0u; d < C; d += 1u) {
    q_relu[d] = relu(queries_cond[query_index * C + d]);
    k_relu[d] = relu(keys_cond[key_index * C + d]);
  }
  var pair_row = array<f32, 16>();
  var act_mlp = array<f32, 16>();
  for (var c = 0u; c < C_PAIR; c += 1u) {
    var value = 0.0;
    for (var d = 0u; d < C; d += 1u) {
      value += q_relu[d] * weights[P_singleToPairCondRow + d * C_PAIR + c];
      value += k_relu[d] * weights[P_singleToPairCondCol + d * C_PAIR + c];
    }
    var offset_term = 0.0;
    for (var axis = 0u; axis < 3u; axis += 1u) {
      offset_term += offsets[axis] * weights[P_embedPairOffsets + axis * C_PAIR + c];
    }
    value += valid * (offset_term + weights[P_embedPairDistances + c] / (1.0 + squared))
      + valid * weights[P_embedPairOffsetsValid + c];
    if (use_trunk) { value += trunk_pair[trunk_base + c]; }
    pair_row[c] = value;
    act_mlp[c] = relu(value);
  }

  var hidden1 = array<f32, 16>();
  var hidden2 = array<f32, 16>();
  for (var c = 0u; c < C_PAIR; c += 1u) {
    var value = 0.0;
    for (var d = 0u; d < C_PAIR; d += 1u) {
      value += act_mlp[d] * weights[P_pairMlp1 + d * C_PAIR + c];
    }
    hidden1[c] = relu(value);
  }
  for (var c = 0u; c < C_PAIR; c += 1u) {
    var value = 0.0;
    for (var d = 0u; d < C_PAIR; d += 1u) {
      value += hidden1[d] * weights[P_pairMlp2 + d * C_PAIR + c];
    }
    hidden2[c] = relu(value);
  }
  for (var c = 0u; c < C_PAIR; c += 1u) {
    var value = 0.0;
    for (var d = 0u; d < C_PAIR; d += 1u) {
      value += hidden2[d] * weights[P_pairMlp3 + d * C_PAIR + c];
    }
    pair[row * C_PAIR + c] = pair_row[c] + value;
  }
}
