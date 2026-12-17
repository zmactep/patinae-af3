const TOKENS: u32 = __N__u;
const C_COND: u32 = 384u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 1.0e-5;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }
fn swish(value: f32) -> f32 { return value / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read> cond: array<f32>;
@group(0) @binding(1) var<storage, read_write> normalised: array<f32>;

var<workgroup> reduce_c: array<f32, 256>;

fn reduce_cond(local: u32, value: f32) -> f32 {
  reduce_c[local] = value;
  workgroupBarrier();
  if (local < 128u) { reduce_c[local] += reduce_c[local + 128u]; }
  workgroupBarrier();
  if (local < 64u) { reduce_c[local] += reduce_c[local + 64u]; }
  workgroupBarrier();
  if (local < 32u) { reduce_c[local] += reduce_c[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_c[local] += reduce_c[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_c[local] += reduce_c[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_c[local] += reduce_c[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_c[local] += reduce_c[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_c[local] += reduce_c[local + 1u]; }
  workgroupBarrier();
  return reduce_c[0];
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let token = group.x + group.y * GRID_WIDTH;
  if (token >= TOKENS) { return; }
  let local = local_id.x;
  let base = token * C_COND;
  let c1 = local + 256u;
  let v0 = cond[base + local];
  var v1 = 0.0;
  var total = v0;
  if (c1 < C_COND) {
    v1 = cond[base + c1];
    total += v1;
  }
  let mean = reduce_cond(local, total) / f32(C_COND);
  workgroupBarrier();
  let d0 = v0 - mean;
  var centred = d0 * d0;
  var d1 = 0.0;
  if (c1 < C_COND) {
    d1 = v1 - mean;
    centred += d1 * d1;
  }
  let inverse = inverseSqrt(reduce_cond(local, centred) / f32(C_COND) + EPSILON);
  normalised[base + local] = d0 * inverse;
  if (c1 < C_COND) {
    normalised[base + c1] = d1 * inverse;
  }
}
