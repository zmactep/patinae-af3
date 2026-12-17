const TOKENS: u32 = __N__u;
const C_SEQ: u32 = 384u;

const C_TRUNK_SEQ: u32 = 384u;
const TARGET_WIDTH: u32 = 447u;
const WIDTH: u32 = 831u;
const NOISE_CHANNELS: u32 = 256u;
const EPSILON: f32 = 1.0e-5;
const W_NOISE_SCALE: u32 = 0u;
const W_NOISE_OFFSET: u32 = 256u;
const W_NOISE_PROJECT: u32 = 512u;

@group(0) @binding(0) var<storage, read> trunk_single: array<f32>;
@group(0) @binding(1) var<storage, read> target_feat: array<f32>;
@group(0) @binding(2) var<storage, read> scale: array<f32>;
@group(0) @binding(3) var<storage, read> projection: array<f32>;
@group(0) @binding(4) var<storage, read> noise: array<f32>;
@group(0) @binding(5) var<storage, read> noise_weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> single: array<f32>;

var<workgroup> normalised: array<f32, 831>;
var<workgroup> noise_norm: array<f32, 256>;
var<workgroup> reduce_s: array<f32, 64>;

fn reduce_sum(local: u32, value: f32) -> f32 {
  reduce_s[local] = value;
  workgroupBarrier();
  if (local < 32u) { reduce_s[local] += reduce_s[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_s[local] += reduce_s[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_s[local] += reduce_s[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_s[local] += reduce_s[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_s[local] += reduce_s[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_s[local] += reduce_s[local + 1u]; }
  workgroupBarrier();
  return reduce_s[0];
}

fn feature(token: u32, index: u32) -> f32 {
  if (index < C_TRUNK_SEQ) { return trunk_single[token * C_TRUNK_SEQ + index]; }
  var source = index;
  return target_feat[token * TARGET_WIDTH + source - C_TRUNK_SEQ];
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let token = group.x;
  if (token >= TOKENS) { return; }
  let local = local_id.x;

  var total = 0.0;
  for (var c = local; c < WIDTH; c += 64u) {
    let f = feature(token, c);
    normalised[c] = f;
    total += f;
  }
  let mean = reduce_sum(local, total) / f32(WIDTH);
  workgroupBarrier();
  var centred = 0.0;
  for (var c = local; c < WIDTH; c += 64u) {
    let d = normalised[c] - mean;
    centred += d * d;
  }
  let inverse_std = inverseSqrt(reduce_sum(local, centred) / f32(WIDTH) + EPSILON);
  for (var c = local; c < WIDTH; c += 64u) {
    normalised[c] = (normalised[c] - mean) * inverse_std * scale[c] + scale[WIDTH + c];
  }

  var noise_total = 0.0;
  for (var c = local; c < NOISE_CHANNELS; c += 64u) {
    let nv = noise[c];
    noise_norm[c] = nv;
    noise_total += nv;
  }
  workgroupBarrier();
  let noise_mean = reduce_sum(local, noise_total) / f32(NOISE_CHANNELS);
  workgroupBarrier();
  var noise_centred = 0.0;
  for (var c = local; c < NOISE_CHANNELS; c += 64u) {
    let d = noise_norm[c] - noise_mean;
    noise_centred += d * d;
  }
  let noise_inverse = inverseSqrt(reduce_sum(local, noise_centred)
    / f32(NOISE_CHANNELS) + EPSILON);
  for (var c = local; c < NOISE_CHANNELS; c += 64u) {
    noise_norm[c] = (noise_norm[c] - noise_mean) * noise_inverse
      * noise_weights[W_NOISE_SCALE + c] + noise_weights[W_NOISE_OFFSET + c];
  }
  workgroupBarrier();

  var val_0 = 0.0;
  var val_1 = 0.0;
  var val_2 = 0.0;
  var val_3 = 0.0;
  var val_4 = 0.0;
  var val_5 = 0.0;
  for (var c = 0u; c < WIDTH; c += 1u) {
    let n_c = normalised[c];
    let p_base = c * C_SEQ + local;
    val_0 += n_c * projection[p_base + 0u];
  val_1 += n_c * projection[p_base + 64u];
  val_2 += n_c * projection[p_base + 128u];
  val_3 += n_c * projection[p_base + 192u];
  val_4 += n_c * projection[p_base + 256u];
  val_5 += n_c * projection[p_base + 320u];
  }
  for (var c = 0u; c < NOISE_CHANNELS; c += 1u) {
    let nn_c = noise_norm[c];
    let np_base = W_NOISE_PROJECT + c * C_SEQ + local;
    val_0 += nn_c * noise_weights[np_base + 0u];
  val_1 += nn_c * noise_weights[np_base + 64u];
  val_2 += nn_c * noise_weights[np_base + 128u];
  val_3 += nn_c * noise_weights[np_base + 192u];
  val_4 += nn_c * noise_weights[np_base + 256u];
  val_5 += nn_c * noise_weights[np_base + 320u];
  }
  let out_base = token * C_SEQ + local;
  single[out_base + 0u] = val_0;
  single[out_base + 64u] = val_1;
  single[out_base + 128u] = val_2;
  single[out_base + 192u] = val_3;
  single[out_base + 256u] = val_4;
  single[out_base + 320u] = val_5;
}
