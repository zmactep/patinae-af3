const QUERY_ROWS: u32 = __Q__u;
const C: u32 = 128u;
const WIDTH: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 1.0e-5;
const W_qSingleCondLayerNormScale: u32 = 0u;
const W_qSingleCondScaleWeights: u32 = 128u;
const W_qSingleCondScaleBias: u32 = 16512u;
const W_qSingleCondBias: u32 = 16640u;
const W_qProjection: u32 = 66048u;
const W_qBias: u32 = 82432u;
const W_gatingQuery: u32 = 115328u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const ROW_TILE: u32 = 4u;
@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> queries_cond: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> gate: array<f32>;

var<workgroup> xq: array<vec4<f32>, 128>;
var<workgroup> qcond: array<vec4<f32>, 128>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let base_row = (group.x + group.y * GRID_WIDTH) * ROW_TILE;
  if (base_row >= QUERY_ROWS) { return; }
  let local = local_id.x;

  for (var c = local; c < C; c += 64u) {
    {
      var xq_v = vec4<f32>(0.0);
      var qc_v = vec4<f32>(0.0);
      {
        let row = min(base_row + 0u, QUERY_ROWS - 1u);
        xq_v.x = act[row * C + c];
        qc_v.x = queries_cond[row * C + c];
      }
      {
        let row = min(base_row + 1u, QUERY_ROWS - 1u);
        xq_v.y = act[row * C + c];
        qc_v.y = queries_cond[row * C + c];
      }
      {
        let row = min(base_row + 2u, QUERY_ROWS - 1u);
        xq_v.z = act[row * C + c];
        qc_v.z = queries_cond[row * C + c];
      }
      {
        let row = min(base_row + 3u, QUERY_ROWS - 1u);
        xq_v.w = act[row * C + c];
        qc_v.w = queries_cond[row * C + c];
      }
      xq[0u + c] = xq_v;
      qcond[0u + c] = qc_v;
    }
  }
  workgroupBarrier();

  var total0 = vec4<f32>(0.0);
  var cond_total0 = vec4<f32>(0.0);
  for (var c = 0u; c < C; c += 1u) {
    total0 += xq[0u + c];
    cond_total0 += qcond[0u + c];
  }
  let mean0 = total0 / vec4<f32>(f32(C));
  let cond_mean0 = cond_total0 / vec4<f32>(f32(C));
  var variance0 = vec4<f32>(0.0);
  var cond_variance0 = vec4<f32>(0.0);
  for (var c = 0u; c < C; c += 1u) {
    {
      let d = xq[0u + c] - mean0;
      variance0 += d * d;
      let e = qcond[0u + c] - cond_mean0;
      cond_variance0 += e * e;
    }
  }
  let inverse0 =
    inverseSqrt(variance0 / vec4<f32>(f32(C)) + vec4<f32>(EPSILON));
  let cond_inverse0 =
    inverseSqrt(cond_variance0 / vec4<f32>(f32(C)) + vec4<f32>(EPSILON));

  workgroupBarrier();
  for (var c = local; c < C; c += 64u) {
    let scale = weights[W_qSingleCondLayerNormScale + c];
    qcond[0u + c] =
      (qcond[0u + c] - cond_mean0) * cond_inverse0 * scale;
  }
  workgroupBarrier();
  {
    let c_0 = local + 0u;
    let c_1 = local + 64u;
    var scale_value_0_0 = vec4<f32>(weights[W_qSingleCondScaleBias + c_0]);
    var shift_0_0 = vec4<f32>(0.0);
    var scale_value_1_0 = vec4<f32>(weights[W_qSingleCondScaleBias + c_1]);
    var shift_1_0 = vec4<f32>(0.0);
    for (var d = 0u; d < C; d += 1u) {
      let w_s_base = W_qSingleCondScaleWeights + d * C;
      let w_b_base = W_qSingleCondBias + d * C;
      let cn_0 = qcond[0u + d];
      {
        let ws = weights[w_s_base + c_0];
        let wb = weights[w_b_base + c_0];
        scale_value_0_0 += cn_0 * ws;
        shift_0_0 += cn_0 * wb;
      }
    {
        let ws = weights[w_s_base + c_1];
        let wb = weights[w_b_base + c_1];
        scale_value_1_0 += cn_0 * ws;
        shift_1_0 += cn_0 * wb;
      }
    }
    xq[0u + c_0] =
      vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-scale_value_0_0))
      * ((xq[0u + c_0] - mean0) * inverse0) + shift_0_0;
    xq[0u + c_1] =
      vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-scale_value_1_0))
      * ((xq[0u + c_1] - mean0) * inverse0) + shift_1_0;
  }
  workgroupBarrier();

  {
    let out_0 = local + 0u;
    let out_1 = local + 64u;
    var a_0_0 = vec4<f32>(weights[W_qBias + out_0]);
    var b_0_0 = vec4<f32>(0.0);
    var a_1_0 = vec4<f32>(weights[W_qBias + out_1]);
    var b_1_0 = vec4<f32>(0.0);
    for (var c = 0u; c < C; c += 1u) {
      let wa_base = W_qProjection + c * WIDTH;
      let wb_base = W_gatingQuery + c * WIDTH;
      let x_0 = xq[0u + c];
      {
        let wa = weights[wa_base + out_0];
        let wb = weights[wb_base + out_0];
        a_0_0 += x_0 * wa;
        b_0_0 += x_0 * wb;
      }
    {
        let wa = weights[wa_base + out_1];
        let wb = weights[wb_base + out_1];
        a_1_0 += x_0 * wa;
        b_1_0 += x_0 * wb;
      }
    }
    {
      let row = base_row + 0u;
      if (row < QUERY_ROWS) {
        q[row * WIDTH + out_0] = a_0_0.x;
        gate[row * WIDTH + out_0] = b_0_0.x;
      }
    }
    {
      let row = base_row + 1u;
      if (row < QUERY_ROWS) {
        q[row * WIDTH + out_0] = a_0_0.y;
        gate[row * WIDTH + out_0] = b_0_0.y;
      }
    }
    {
      let row = base_row + 2u;
      if (row < QUERY_ROWS) {
        q[row * WIDTH + out_0] = a_0_0.z;
        gate[row * WIDTH + out_0] = b_0_0.z;
      }
    }
    {
      let row = base_row + 3u;
      if (row < QUERY_ROWS) {
        q[row * WIDTH + out_0] = a_0_0.w;
        gate[row * WIDTH + out_0] = b_0_0.w;
      }
    }
    {
      let row = base_row + 0u;
      if (row < QUERY_ROWS) {
        q[row * WIDTH + out_1] = a_1_0.x;
        gate[row * WIDTH + out_1] = b_1_0.x;
      }
    }
    {
      let row = base_row + 1u;
      if (row < QUERY_ROWS) {
        q[row * WIDTH + out_1] = a_1_0.y;
        gate[row * WIDTH + out_1] = b_1_0.y;
      }
    }
    {
      let row = base_row + 2u;
      if (row < QUERY_ROWS) {
        q[row * WIDTH + out_1] = a_1_0.z;
        gate[row * WIDTH + out_1] = b_1_0.z;
      }
    }
    {
      let row = base_row + 3u;
      if (row < QUERY_ROWS) {
        q[row * WIDTH + out_1] = a_1_0.w;
        gate[row * WIDTH + out_1] = b_1_0.w;
      }
    }
  }
}
