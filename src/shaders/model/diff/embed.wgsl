const ROWS: u32 = __N__u;
const C_IN: u32 = 384u;
const C_OUT: u32 = 768u;
const LANES: u32 = 256u;
const EPSILON: f32 = 1.0e-5;

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> projection: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> addend: array<f32>;

var<workgroup> normalised: array<f32, 384>;
var<workgroup> reduce_a: array<f32, 256>;

fn reduce_sum(local: u32, value: f32) -> f32 {
  reduce_a[local] = value;
  workgroupBarrier();
  if (local < 128u) { reduce_a[local] += reduce_a[local + 128u]; }
  workgroupBarrier();
  if (local < 64u) { reduce_a[local] += reduce_a[local + 64u]; }
  workgroupBarrier();
  if (local < 32u) { reduce_a[local] += reduce_a[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_a[local] += reduce_a[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_a[local] += reduce_a[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_a[local] += reduce_a[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_a[local] += reduce_a[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_a[local] += reduce_a[local + 1u]; }
  workgroupBarrier();
  return reduce_a[0];
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let row = group.x;
  if (row >= ROWS) { return; }
  let local = local_id.x;
  let base = row * C_IN;

  var total = 0.0;
  for (var c = local; c < C_IN; c += LANES) {
    let v = input[base + c];
    normalised[c] = v;
    total += v;
  }
  let mean = reduce_sum(local, total) / f32(C_IN);
  workgroupBarrier();
  var centred = 0.0;
  for (var c = local; c < C_IN; c += LANES) {
    let d = normalised[c] - mean;
    centred += d * d;
  }
  let inverse = inverseSqrt(reduce_sum(local, centred) / f32(C_IN) + EPSILON);
  for (var c = local; c < C_IN; c += LANES) {
    normalised[c] = (normalised[c] - mean) * inverse * scale[c] + scale[C_IN + c];
  }
  workgroupBarrier();

  var val_0 = 0.0;
  var val_1 = 0.0;
  var val_2 = 0.0;
  for (var c = 0u; c < C_IN; c += 1u) {
    let n_c = normalised[c];
    let p_base = c * C_OUT + local;
    val_0 += n_c * projection[p_base + 0u];
  val_1 += n_c * projection[p_base + 256u];
  val_2 += n_c * projection[p_base + 512u];
  }
  let out_base = row * C_OUT + local;
  output[out_base + 0u] = val_0 + addend[out_base + 0u];
  output[out_base + 256u] = val_1 + addend[out_base + 256u];
  output[out_base + 512u] = val_2 + addend[out_base + 512u];
}
