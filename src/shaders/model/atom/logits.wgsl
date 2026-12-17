const SUBSETS: u32 = (__Q__u / 32u);
const QUERIES: u32 = 32u;
const KEYS: u32 = __K__u;
const PAIR_ROWS: u32 = __Q__u * __K__u;
const C_PAIR: u32 = 16u;
const HEADS: u32 = 4u;
const BLOCKS: u32 = 3u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 1.0e-5;
const SCALE: f32 = 0.17677669529663687;
const P_pairInputLayerNormScale: u32 = 4944u;
const P_pairLogitsProjection: u32 = 4960u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

@group(0) @binding(0) var<storage, read> pair: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x + id.y * GRID_WIDTH * 64u;
  if (row >= PAIR_ROWS) { return; }
  let base = row * C_PAIR;
  var norm_pair: array<f32, C_PAIR>;
  var total = 0.0;
  for (var c = 0u; c < C_PAIR; c += 1u) {
    let v = pair[base + c];
    norm_pair[c] = v;
    total += v;
  }
  let mean = total / f32(C_PAIR);
  var variance = 0.0;
  for (var c = 0u; c < C_PAIR; c += 1u) {
    let d = norm_pair[c] - mean;
    variance += d * d;
  }
  let inverse = inverseSqrt(variance / f32(C_PAIR) + EPSILON);
  for (var c = 0u; c < C_PAIR; c += 1u) {
    norm_pair[c] = (norm_pair[c] - mean) * inverse * weights[P_pairInputLayerNormScale + c];
  }

  let key = row % KEYS;
  let query_index = row / KEYS;
  let subset = query_index / QUERIES;
  let query = query_index % QUERIES;
  for (var block = 0u; block < BLOCKS; block += 1u) {
    for (var head = 0u; head < HEADS; head += 1u) {
      var value = 0.0;
      for (var c = 0u; c < C_PAIR; c += 1u) {

        value += norm_pair[c]
          * weights[P_pairLogitsProjection + c * BLOCKS * HEADS + block * HEADS + head];
      }
      let out = ((block * SUBSETS + subset) * HEADS + head) * QUERIES * KEYS
        + query * KEYS + key;
      logits[out] = value;
    }
  }
}
