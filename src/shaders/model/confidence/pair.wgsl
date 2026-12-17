const TOKENS: u32 = __N__u;
const PAIRS: u32 = (__N__u * __N__u);
const C_Z: u32 = 128u;
const BINS: u32 = 64u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;

const CENTRES = array<f32, 64>(0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25, 5.75, 6.25, 6.75, 7.25, 7.75, 8.25, 8.75, 9.25, 9.75, 10.25, 10.75, 11.25, 11.75, 12.25, 12.75, 13.25, 13.75, 14.25, 14.75, 15.25, 15.75, 16.25, 16.75, 17.25, 17.75, 18.25, 18.75, 19.25, 19.75, 20.25, 20.75, 21.25, 21.75, 22.25, 22.75, 23.25, 23.75, 24.25, 24.75, 25.25, 25.75, 26.25, 26.75, 27.25, 27.75, 28.25, 28.75, 29.25, 29.75, 30.25, 30.75, 31.25, 31.75);

const W_LN_SCALE: u32 = 0u;
const W_LN_OFFSET: u32 = 128u;
const W_PAE_SCALE: u32 = 8448u;
const W_PAE_OFFSET: u32 = 8576u;
const W_HALF: u32 = 256u;
const W_PAE: u32 = 8704u;

@group(0) @binding(2) var<storage, read> pair_mask: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> pde: array<f32>;
@group(0) @binding(5) var<storage, read_write> pae: array<f32>;

@group(0) @binding(6) var<storage, read_write> tm_adjusted: array<f32>;

@group(0) @binding(7) var<storage, read> tm_weights: array<f32>;

var<workgroup> norm_row: array<f32, 128>;
var<workgroup> norm_transposed: array<f32, 128>;
var<workgroup> norm_pae: array<f32, 128>;
var<workgroup> distance: array<f32, 64>;
var<workgroup> aligned: array<f32, 64>;
var<workgroup> reduce_v4: array<vec4<f32>, 64>;

fn reduce_two_stats(v: vec4<f32>, local: u32) -> vec4<f32> {
  reduce_v4[local] = v;
  workgroupBarrier();
  if (local < 32u) { reduce_v4[local] += reduce_v4[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_v4[local] += reduce_v4[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_v4[local] += reduce_v4[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_v4[local] += reduce_v4[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_v4[local] += reduce_v4[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_v4[local] += reduce_v4[local + 1u]; }
  workgroupBarrier();
  let s = reduce_v4[0];
  let mean1 = s.x / f32(C_Z);
  let var1 = s.y / f32(C_Z) - mean1 * mean1;
  let mean2 = s.z / f32(C_Z);
  let var2 = s.w / f32(C_Z) - mean2 * mean2;
  return vec4<f32>(mean1, inverseSqrt(var1 + EPSILON), mean2, inverseSqrt(var2 + EPSILON));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let row = group.x + group.y * GRID_WIDTH;
  if (row >= PAIRS) { return; }
  let i = row / TOKENS;
  let j = row % TOKENS;
  let transposed = j * TOKENS + i;
  let local = local_id.x;

  var own_tot = 0.0; var own_sq = 0.0;
  var oth_tot = 0.0; var oth_sq = 0.0;
  for (var c = local; c < C_Z; c += 64u) {
    let vo = load_pair(row * C_Z + c);
    let vt = load_pair(transposed * C_Z + c);
    own_tot += vo; own_sq += vo * vo;
    oth_tot += vt; oth_sq += vt * vt;
  }
  let both = reduce_two_stats(vec4<f32>(own_tot, own_sq, oth_tot, oth_sq), local);
  let own = both.xy;
  let other = both.zw;
  for (var c = local; c < C_Z; c += 64u) {
    let centred = (load_pair(row * C_Z + c) - own.x) * own.y;
    norm_row[c] = centred * weights[W_LN_SCALE + c] + weights[W_LN_OFFSET + c];
    norm_transposed[c] = (load_pair(transposed * C_Z + c) - other.x) * other.y
      * weights[W_LN_SCALE + c] + weights[W_LN_OFFSET + c];

    norm_pae[c] = centred * weights[W_PAE_SCALE + c] + weights[W_PAE_OFFSET + c];
  }
  workgroupBarrier();

  for (var b = local; b < BINS; b += 64u) {
    var half_own = 0.0;
    var half_other = 0.0;
    var pae_total = 0.0;

    for (var c = 0u; c < C_Z; c += 1u) {
      let half_weight = weights[W_HALF + c * BINS + b];
      half_own += norm_row[c] * half_weight;
      half_other += norm_transposed[c] * half_weight;
      pae_total += norm_pae[c] * weights[W_PAE + c * BINS + b];
    }
    distance[b] = half_own + half_other;
    aligned[b] = pae_total;
  }
  workgroupBarrier();

  if (local == 0u) {
    var largest = -3.0e38;
    for (var b = 0u; b < BINS; b += 1u) { largest = max(largest, distance[b]); }
    var total = 0.0;
    var weighted = 0.0;
    for (var b = 0u; b < BINS; b += 1u) {
      let probability = exp(distance[b] - largest);
      total += probability;
      weighted += probability * CENTRES[b];
    }
    pde[row] = pair_mask[row] * (weighted / total);

    var pae_largest = -3.0e38;
    for (var b = 0u; b < BINS; b += 1u) { pae_largest = max(pae_largest, aligned[b]); }
    var pae_sum = 0.0;
    var pae_weighted = 0.0;
    for (var b = 0u; b < BINS; b += 1u) {
      let probability = exp(aligned[b] - pae_largest);
      pae_sum += probability;
      pae_weighted += probability * CENTRES[b];
    }
    pae[row] = pair_mask[row] * (pae_weighted / pae_sum);

    var tm_term = 0.0;
    for (var b = 0u; b < BINS; b += 1u) {
      tm_term += (exp(aligned[b] - pae_largest) / pae_sum) * tm_weights[b];
    }
    tm_adjusted[row] = tm_term;

  }
}
