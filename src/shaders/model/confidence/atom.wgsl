const TOKENS: u32 = __N__u;
const C_S: u32 = 384u;
const DENSE: u32 = 24u;
const BINS: u32 = 64u;
const PLDDT_BINS: u32 = 50u;
const EPSILON: f32 = 0.00001;

const PLDDT_CENTRES = array<f32, 50>(0.01, 0.03, 0.05, 0.06999999999999999, 0.09, 0.11, 0.13, 0.15000000000000002, 0.17, 0.19, 0.21000000000000002, 0.23, 0.25, 0.27, 0.29000000000000004, 0.31, 0.33, 0.35000000000000003, 0.37, 0.39, 0.41000000000000003, 0.43, 0.45, 0.47000000000000003, 0.49, 0.51, 0.53, 0.55, 0.5700000000000001, 0.59, 0.61, 0.63, 0.65, 0.67, 0.6900000000000001, 0.71, 0.73, 0.75, 0.77, 0.79, 0.81, 0.83, 0.85, 0.87, 0.89, 0.91, 0.93, 0.95, 0.97, 0.99);
const W_PLDDT_SCALE: u32 = 16896u;
const W_PLDDT_OFFSET: u32 = 17280u;
const W_RESOLVED_SCALE: u32 = 478464u;
const W_RESOLVED_OFFSET: u32 = 478848u;
const W_PLDDT: u32 = 17664u;
const W_RESOLVED: u32 = 479232u;

@group(0) @binding(0) var<storage, read> single: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> plddt: array<f32>;
@group(0) @binding(3) var<storage, read_write> resolved: array<f32>;

var<workgroup> plddt_norm: array<f32, 384>;
var<workgroup> resolved_norm: array<f32, 384>;
var<workgroup> reduce_a: array<f32, 64>;
var<workgroup> reduce_b: array<f32, 64>;
var<workgroup> plddt_logits: array<f32, 1200>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let token = group.x;
  if (token >= TOKENS) { return; }
  let local = local_id.x;
  let base = token * C_S;

  var total = 0.0;
  var squares = 0.0;
  for (var c = local; c < C_S; c += 64u) {
    let value = single[base + c];
    total += value;
    squares += value * value;
  }
  reduce_a[local] = total;
  reduce_b[local] = squares;
  workgroupBarrier();
  if (local < 32u) { reduce_a[local] += reduce_a[local + 32u]; reduce_b[local] += reduce_b[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_a[local] += reduce_a[local + 16u]; reduce_b[local] += reduce_b[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_a[local] += reduce_a[local + 8u]; reduce_b[local] += reduce_b[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_a[local] += reduce_a[local + 4u]; reduce_b[local] += reduce_b[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_a[local] += reduce_a[local + 2u]; reduce_b[local] += reduce_b[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_a[local] += reduce_a[local + 1u]; reduce_b[local] += reduce_b[local + 1u]; }
  workgroupBarrier();
  let mean = reduce_a[0] / f32(C_S);
  let squares_total = reduce_b[0];
  let variance = squares_total / f32(C_S) - mean * mean;
  let inverse_std = inverseSqrt(variance + EPSILON);
  workgroupBarrier();
  for (var c = local; c < C_S; c += 64u) {
    let centered = (single[base + c] - mean) * inverse_std;
    plddt_norm[c] = centered * weights[W_PLDDT_SCALE + c] + weights[W_PLDDT_OFFSET + c];
    resolved_norm[c] = centered * weights[W_RESOLVED_SCALE + c] + weights[W_RESOLVED_OFFSET + c];
  }
  workgroupBarrier();

  var sb = local;
  for (; sb + 192u < DENSE * PLDDT_BINS; sb += 256u) {
    var l0 = 0.0; var l1 = 0.0; var l2 = 0.0; var l3 = 0.0;
    for (var c = 0u; c < C_S; c += 1u) {
      let pn = plddt_norm[c];
      let w_base = W_PLDDT + c * DENSE * PLDDT_BINS + sb;
      l0 += pn * weights[w_base];
      l1 += pn * weights[w_base + 64u];
      l2 += pn * weights[w_base + 128u];
      l3 += pn * weights[w_base + 192u];
    }
    plddt_logits[sb] = l0;
    plddt_logits[sb + 64u] = l1;
    plddt_logits[sb + 128u] = l2;
    plddt_logits[sb + 192u] = l3;
  }
  for (; sb < DENSE * PLDDT_BINS; sb += 64u) {
    var logit = 0.0;
    for (var c = 0u; c < C_S; c += 1u) {
      logit += plddt_norm[c] * weights[W_PLDDT + c * DENSE * PLDDT_BINS + sb];
    }
    plddt_logits[sb] = logit;
  }
  for (var sb2 = local; sb2 < DENSE * 2u; sb2 += 64u) {
    var logit = 0.0;
    for (var c = 0u; c < C_S; c += 1u) {
      logit += resolved_norm[c] * weights[W_RESOLVED + c * DENSE * 2u + sb2];
    }
    resolved[token * DENSE * 2u + sb2] = logit;
  }
  workgroupBarrier();

  for (var slot = local; slot < DENSE; slot += 64u) {
    let slot_base = slot * PLDDT_BINS;
    var largest = -3.0e38;
    for (var b = 0u; b < PLDDT_BINS; b += 1u) {
      largest = max(largest, plddt_logits[slot_base + b]);
    }
    var total_p = 0.0;
    var weighted = 0.0;
    for (var b = 0u; b < PLDDT_BINS; b += 1u) {
      let probability = exp(plddt_logits[slot_base + b] - largest);
      total_p += probability;
      weighted += probability * PLDDT_CENTRES[b];
    }
    plddt[token * DENSE + slot] = 100.0 * weighted / total_p;
  }
}
