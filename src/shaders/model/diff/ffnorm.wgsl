const TOKENS: u32 = __N__u;
const C: u32 = 768u;
const C_COND: u32 = 384u;
const EPSILON: f32 = 1.0e-5;
const W_ffwSingleCondLayerNormScale: u32 = 3836544u;
const W_ffwSingleCondScaleWeights: u32 = 3836928u;
const W_ffwSingleCondScaleBias: u32 = 4131840u;
const W_ffwSingleCondBias: u32 = 4132608u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }
fn swish(value: f32) -> f32 { return value / (1.0 + exp(-value)); }

const TILE: u32 = 4u;
@group(0) @binding(0) var<storage, read> cond: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> act: array<f32>;
@group(0) @binding(3) var<storage, read_write> xbuf: array<f32>;

var<workgroup> cond_norm: array<vec4<f32>, 384>;
var<workgroup> reduce_a: array<vec4<f32>, 256>;

fn reduce_sum(local: u32, value: vec4<f32>) -> vec4<f32> {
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
  let base_token = group.x * TILE;
  if (base_token >= TOKENS) { return; }
  let local = local_id.x;

  for (var c = local; c < C_COND; c += 256u) {
    let at = c;
    let w_ln = weights[W_ffwSingleCondLayerNormScale + at];
    {
      var cn = vec4<f32>(0.0);
      {
        let token = min(base_token + 0u, TOKENS - 1u);
        let value = cond[token * C_COND + at] * w_ln;
        cn.x = value;
      }
      {
        let token = min(base_token + 1u, TOKENS - 1u);
        let value = cond[token * C_COND + at] * w_ln;
        cn.y = value;
      }
      {
        let token = min(base_token + 2u, TOKENS - 1u);
        let value = cond[token * C_COND + at] * w_ln;
        cn.z = value;
      }
      {
        let token = min(base_token + 3u, TOKENS - 1u);
        let value = cond[token * C_COND + at] * w_ln;
        cn.w = value;
      }
      cond_norm[0u + c] = cn;
    }
  }

  let c_0 = local + 0u;
  let c_1 = local + 256u;
  let c_2 = local + 512u;
  var act_0_0 = vec4<f32>(0.0);
  var act_1_0 = vec4<f32>(0.0);
  var act_2_0 = vec4<f32>(0.0);
  {
    {
      let token = min(base_token + 0u, TOKENS - 1u);
      let base = token * C;
      act_0_0.x = act[base + c_0];
  act_1_0.x = act[base + c_1];
  act_2_0.x = act[base + c_2];
    }
    {
      let token = min(base_token + 1u, TOKENS - 1u);
      let base = token * C;
      act_0_0.y = act[base + c_0];
  act_1_0.y = act[base + c_1];
  act_2_0.y = act[base + c_2];
    }
    {
      let token = min(base_token + 2u, TOKENS - 1u);
      let base = token * C;
      act_0_0.z = act[base + c_0];
  act_1_0.z = act[base + c_1];
  act_2_0.z = act[base + c_2];
    }
    {
      let token = min(base_token + 3u, TOKENS - 1u);
      let base = token * C;
      act_0_0.w = act[base + c_0];
  act_1_0.w = act[base + c_1];
  act_2_0.w = act[base + c_2];
    }
    var total_0 = vec4<f32>(0.0);
    total_0 += act_0_0;
  total_0 += act_1_0;
  total_0 += act_2_0;
    let act_mean_0 = reduce_sum(local, total_0) / vec4<f32>(f32(C));
    workgroupBarrier();
    var centred_0 = vec4<f32>(0.0);
    {
      let d_0_0 = act_0_0 - act_mean_0;
      act_0_0 = d_0_0;
      centred_0 += d_0_0 * d_0_0;
    }
  {
      let d_1_0 = act_1_0 - act_mean_0;
      act_1_0 = d_1_0;
      centred_0 += d_1_0 * d_1_0;
    }
  {
      let d_2_0 = act_2_0 - act_mean_0;
      act_2_0 = d_2_0;
      centred_0 += d_2_0 * d_2_0;
    }
    let act_inv_0 = inverseSqrt(reduce_sum(local, centred_0) / vec4<f32>(f32(C)) + vec4<f32>(EPSILON));
    act_0_0 *= act_inv_0;
  act_1_0 *= act_inv_0;
  act_2_0 *= act_inv_0;

  }

  var scale_0_0 = vec4<f32>(weights[W_ffwSingleCondScaleBias + c_0]);
  var shift_0_0 = vec4<f32>(0.0);
  var scale_1_0 = vec4<f32>(weights[W_ffwSingleCondScaleBias + c_1]);
  var shift_1_0 = vec4<f32>(0.0);
  var scale_2_0 = vec4<f32>(weights[W_ffwSingleCondScaleBias + c_2]);
  var shift_2_0 = vec4<f32>(0.0);
  for (var d = 0u; d < C_COND; d += 1u) {
    let w_scale_base = W_ffwSingleCondScaleWeights + d * C;
    let w_bias_base = W_ffwSingleCondBias + d * C;
    let cn_0 = cond_norm[0u + d];
    {
      let ws = weights[w_scale_base + c_0];
      let wb = weights[w_bias_base + c_0];
      scale_0_0 += cn_0 * ws;
      shift_0_0 += cn_0 * wb;
    }
  {
      let ws = weights[w_scale_base + c_1];
      let wb = weights[w_bias_base + c_1];
      scale_1_0 += cn_0 * ws;
      shift_1_0 += cn_0 * wb;
    }
  {
      let ws = weights[w_scale_base + c_2];
      let wb = weights[w_bias_base + c_2];
      scale_2_0 += cn_0 * ws;
      shift_2_0 += cn_0 * wb;
    }
  }
  {
    let out_0_0 =
      (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-scale_0_0))) * act_0_0 + shift_0_0;
    {
      let token = base_token + 0u;
      if (token < TOKENS) {
        xbuf[token * C + c_0] = out_0_0.x;
      }
    }
      {
      let token = base_token + 1u;
      if (token < TOKENS) {
        xbuf[token * C + c_0] = out_0_0.y;
      }
    }
      {
      let token = base_token + 2u;
      if (token < TOKENS) {
        xbuf[token * C + c_0] = out_0_0.z;
      }
    }
      {
      let token = base_token + 3u;
      if (token < TOKENS) {
        xbuf[token * C + c_0] = out_0_0.w;
      }
    }
  }
  {
    let out_1_0 =
      (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-scale_1_0))) * act_1_0 + shift_1_0;
    {
      let token = base_token + 0u;
      if (token < TOKENS) {
        xbuf[token * C + c_1] = out_1_0.x;
      }
    }
      {
      let token = base_token + 1u;
      if (token < TOKENS) {
        xbuf[token * C + c_1] = out_1_0.y;
      }
    }
      {
      let token = base_token + 2u;
      if (token < TOKENS) {
        xbuf[token * C + c_1] = out_1_0.z;
      }
    }
      {
      let token = base_token + 3u;
      if (token < TOKENS) {
        xbuf[token * C + c_1] = out_1_0.w;
      }
    }
  }
  {
    let out_2_0 =
      (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-scale_2_0))) * act_2_0 + shift_2_0;
    {
      let token = base_token + 0u;
      if (token < TOKENS) {
        xbuf[token * C + c_2] = out_2_0.x;
      }
    }
      {
      let token = base_token + 1u;
      if (token < TOKENS) {
        xbuf[token * C + c_2] = out_2_0.y;
      }
    }
      {
      let token = base_token + 2u;
      if (token < TOKENS) {
        xbuf[token * C + c_2] = out_2_0.z;
      }
    }
      {
      let token = base_token + 3u;
      if (token < TOKENS) {
        xbuf[token * C + c_2] = out_2_0.w;
      }
    }
  }
}
