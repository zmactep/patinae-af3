const QUERY_ROWS: u32 = __Q__u;
const C: u32 = 128u;
const WIDTH: u32 = 128u;
const INTERMEDIATE: u32 = 256u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 1.0e-5;
const W_Transition2: u32 = 131712u;
const W_AdaptiveZeroCondWeights: u32 = 148096u;
const W_AdaptiveZeroCondBias: u32 = 164480u;
const W_ffwSingleCondLayerNormScale: u32 = 164608u;
const W_ffwSingleCondScaleWeights: u32 = 164736u;
const W_ffwSingleCondScaleBias: u32 = 181120u;
const W_ffwSingleCondBias: u32 = 181248u;
const W_ffwTransition1: u32 = 197632u;
const W_ffwTransition2: u32 = 263168u;
const W_ffwAdaptiveZeroCondWeights: u32 = 295936u;
const W_ffwAdaptiveZeroCondBias: u32 = 312320u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const ROW_TILE: u32 = 4u;
@group(0) @binding(0) var<storage, read> gathered: array<f32>;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> queries_cond: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> act: array<f32>;

var<workgroup> gated: array<vec4<f32>, 128>;
var<workgroup> after: array<vec4<f32>, 128>;

var<workgroup> cond_raw: array<vec4<f32>, 128>;
var<workgroup> wide: array<vec4<f32>, 256>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let base_row = (group.x + group.y * GRID_WIDTH) * ROW_TILE;
  if (base_row >= QUERY_ROWS) { return; }
  let local = local_id.x;

  for (var w = local; w < WIDTH; w += 64u) {
    {
      var gv = vec4<f32>(0.0);
      {
        let row = min(base_row + 0u, QUERY_ROWS - 1u);
        gv.x = gathered[row * WIDTH + w] * logistic(gate[row * WIDTH + w]);
      }
      {
        let row = min(base_row + 1u, QUERY_ROWS - 1u);
        gv.y = gathered[row * WIDTH + w] * logistic(gate[row * WIDTH + w]);
      }
      {
        let row = min(base_row + 2u, QUERY_ROWS - 1u);
        gv.z = gathered[row * WIDTH + w] * logistic(gate[row * WIDTH + w]);
      }
      {
        let row = min(base_row + 3u, QUERY_ROWS - 1u);
        gv.w = gathered[row * WIDTH + w] * logistic(gate[row * WIDTH + w]);
      }
      gated[0u + w] = gv;
    }
  }
  for (var c = local; c < C; c += 64u) {
    {
      var cv = vec4<f32>(0.0);
      {
        let row = min(base_row + 0u, QUERY_ROWS - 1u);
        cv.x = queries_cond[row * C + c];
      }
      {
        let row = min(base_row + 1u, QUERY_ROWS - 1u);
        cv.y = queries_cond[row * C + c];
      }
      {
        let row = min(base_row + 2u, QUERY_ROWS - 1u);
        cv.z = queries_cond[row * C + c];
      }
      {
        let row = min(base_row + 3u, QUERY_ROWS - 1u);
        cv.w = queries_cond[row * C + c];
      }
      cond_raw[0u + c] = cv;
    }
  }
  workgroupBarrier();

  {
    let c_0 = local + 0u;
    let c_1 = local + 64u;
    var projected_0_0 = vec4<f32>(0.0);
    var projected_1_0 = vec4<f32>(0.0);
    for (var w = 0u; w < WIDTH; w += 1u) {
      let w_base = W_Transition2 + w * C;
      let g_0 = gated[0u + w];
      {
        let weight = weights[w_base + c_0];
        projected_0_0 += g_0 * weight;
      }
    {
        let weight = weights[w_base + c_1];
        projected_1_0 += g_0 * weight;
      }
    }
    var zero_0_0 = vec4<f32>(weights[W_AdaptiveZeroCondBias + c_0]);
    var zero_1_0 = vec4<f32>(weights[W_AdaptiveZeroCondBias + c_1]);
    for (var d = 0u; d < C; d += 1u) {
      let w_base = W_AdaptiveZeroCondWeights + d * C;
      let cr_0 = cond_raw[0u + d];
      {
        let weight = weights[w_base + c_0];
        zero_0_0 += cr_0 * weight;
      }
    {
        let weight = weights[w_base + c_1];
        zero_1_0 += cr_0 * weight;
      }
    }
    {
      var af_v = vec4<f32>(0.0);

      {
        let row = min(base_row + 0u, QUERY_ROWS - 1u);
        let a_val = act[row * C + c_0];

        af_v.x = a_val + projected_0_0.x * logistic(zero_0_0.x);
      }
      {
        let row = min(base_row + 1u, QUERY_ROWS - 1u);
        let a_val = act[row * C + c_0];

        af_v.y = a_val + projected_0_0.y * logistic(zero_0_0.y);
      }
      {
        let row = min(base_row + 2u, QUERY_ROWS - 1u);
        let a_val = act[row * C + c_0];

        af_v.z = a_val + projected_0_0.z * logistic(zero_0_0.z);
      }
      {
        let row = min(base_row + 3u, QUERY_ROWS - 1u);
        let a_val = act[row * C + c_0];

        af_v.w = a_val + projected_0_0.w * logistic(zero_0_0.w);
      }

      after[0u + c_0] = af_v;
    }
    {
      var af_v = vec4<f32>(0.0);

      {
        let row = min(base_row + 0u, QUERY_ROWS - 1u);
        let a_val = act[row * C + c_1];

        af_v.x = a_val + projected_1_0.x * logistic(zero_1_0.x);
      }
      {
        let row = min(base_row + 1u, QUERY_ROWS - 1u);
        let a_val = act[row * C + c_1];

        af_v.y = a_val + projected_1_0.y * logistic(zero_1_0.y);
      }
      {
        let row = min(base_row + 2u, QUERY_ROWS - 1u);
        let a_val = act[row * C + c_1];

        af_v.z = a_val + projected_1_0.z * logistic(zero_1_0.z);
      }
      {
        let row = min(base_row + 3u, QUERY_ROWS - 1u);
        let a_val = act[row * C + c_1];

        af_v.w = a_val + projected_1_0.w * logistic(zero_1_0.w);
      }

      after[0u + c_1] = af_v;
    }
  }
  workgroupBarrier();

  var total0 = vec4<f32>(0.0);
  var cond_total0 = vec4<f32>(0.0);
  for (var c = 0u; c < C; c += 1u) {
    total0 += after[0u + c];
    cond_total0 += cond_raw[0u + c];
  }
  let mean0 = total0 / vec4<f32>(f32(C));
  let cond_mean0 = cond_total0 / vec4<f32>(f32(C));
  var variance0 = vec4<f32>(0.0);
  var cond_variance0 = vec4<f32>(0.0);
  for (var c = 0u; c < C; c += 1u) {
    {
      let d = after[0u + c] - mean0;
      variance0 += d * d;
      let e = cond_raw[0u + c] - cond_mean0;
      cond_variance0 += e * e;
    }
  }
  let inverse0 =
    inverseSqrt(variance0 / vec4<f32>(f32(C)) + vec4<f32>(EPSILON));
  let cond_inverse0 =
    inverseSqrt(cond_variance0 / vec4<f32>(f32(C)) + vec4<f32>(EPSILON));
  for (var c = local; c < C; c += 64u) {
    let scale = weights[W_ffwSingleCondLayerNormScale + c];
    wide[0u + c] =
      (cond_raw[0u + c] - cond_mean0) * cond_inverse0 * scale;
  }
  workgroupBarrier();

  {
    let c_0 = local + 0u;
    let c_1 = local + 64u;
    var scale_value_0_0 = vec4<f32>(weights[W_ffwSingleCondScaleBias + c_0]);
    var shift_0_0 = vec4<f32>(0.0);
    var scale_value_1_0 = vec4<f32>(weights[W_ffwSingleCondScaleBias + c_1]);
    var shift_1_0 = vec4<f32>(0.0);
    for (var d = 0u; d < C; d += 1u) {
      let ws_base = W_ffwSingleCondScaleWeights + d * C;
      let wb_base = W_ffwSingleCondBias + d * C;
      let cn_0 = wide[0u + d];
      {
        let ws = weights[ws_base + c_0];
        let wb = weights[wb_base + c_0];
        scale_value_0_0 += cn_0 * ws;
        shift_0_0 += cn_0 * wb;
      }
    {
        let ws = weights[ws_base + c_1];
        let wb = weights[wb_base + c_1];
        scale_value_1_0 += cn_0 * ws;
        shift_1_0 += cn_0 * wb;
      }
    }
    gated[0u + c_0] =
      vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-scale_value_0_0))
      * ((after[0u + c_0] - mean0) * inverse0) + shift_0_0;
    gated[0u + c_1] =
      vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-scale_value_1_0))
      * ((after[0u + c_1] - mean0) * inverse0) + shift_1_0;
  }
  workgroupBarrier();

  let doubled = INTERMEDIATE * 2u;
  {
    let i_0 = local + 0u;
    let i_1 = local + 64u;
    let i_2 = local + 128u;
    let i_3 = local + 192u;
    var gate_value_0_0 = vec4<f32>(0.0);
    var value_0_0 = vec4<f32>(0.0);
    var gate_value_1_0 = vec4<f32>(0.0);
    var value_1_0 = vec4<f32>(0.0);
    var gate_value_2_0 = vec4<f32>(0.0);
    var value_2_0 = vec4<f32>(0.0);
    var gate_value_3_0 = vec4<f32>(0.0);
    var value_3_0 = vec4<f32>(0.0);

    for (var c = 0u; c < C; c += 1u) {
      let column = W_ffwTransition1 + c * doubled;

      let xc_0 = gated[0u + c];
      {
        let wg = weights[column + i_0];
        let wv = weights[column + INTERMEDIATE + i_0];

        gate_value_0_0 += xc_0 * wg;
        value_0_0 += xc_0 * wv;

      }
    {
        let wg = weights[column + i_1];
        let wv = weights[column + INTERMEDIATE + i_1];

        gate_value_1_0 += xc_0 * wg;
        value_1_0 += xc_0 * wv;

      }
    {
        let wg = weights[column + i_2];
        let wv = weights[column + INTERMEDIATE + i_2];

        gate_value_2_0 += xc_0 * wg;
        value_2_0 += xc_0 * wv;

      }
    {
        let wg = weights[column + i_3];
        let wv = weights[column + INTERMEDIATE + i_3];

        gate_value_3_0 += xc_0 * wg;
        value_3_0 += xc_0 * wv;

      }
    }
    wide[0u + i_0] =
      gate_value_0_0 / (vec4<f32>(1.0) + exp(-gate_value_0_0)) * value_0_0;
    wide[0u + i_1] =
      gate_value_1_0 / (vec4<f32>(1.0) + exp(-gate_value_1_0)) * value_1_0;
    wide[0u + i_2] =
      gate_value_2_0 / (vec4<f32>(1.0) + exp(-gate_value_2_0)) * value_2_0;
    wide[0u + i_3] =
      gate_value_3_0 / (vec4<f32>(1.0) + exp(-gate_value_3_0)) * value_3_0;
  }
  workgroupBarrier();

  {
    let c_0 = local + 0u;
    let c_1 = local + 64u;
    var projected_0_0 = vec4<f32>(0.0);
    var projected_1_0 = vec4<f32>(0.0);
    for (var i = 0u; i < INTERMEDIATE; i += 1u) {
      let w_base = W_ffwTransition2 + i * C;
      let w_0 = wide[0u + i];
      {
        let weight = weights[w_base + c_0];
        projected_0_0 += w_0 * weight;
      }
    {
        let weight = weights[w_base + c_1];
        projected_1_0 += w_0 * weight;
      }
    }
    var zero_0_0 = vec4<f32>(weights[W_ffwAdaptiveZeroCondBias + c_0]);
    var zero_1_0 = vec4<f32>(weights[W_ffwAdaptiveZeroCondBias + c_1]);
    for (var d = 0u; d < C; d += 1u) {
      let w_base = W_ffwAdaptiveZeroCondWeights + d * C;
      let cr_0 = cond_raw[0u + d];
      {
        let weight = weights[w_base + c_0];
        zero_0_0 += cr_0 * weight;
      }
    {
        let weight = weights[w_base + c_1];
        zero_1_0 += cr_0 * weight;
      }
    }
    {
      let row = base_row + 0u;
      if (row < QUERY_ROWS) {
        act[row * C + c_0] = after[0u + c_0].x
          + projected_0_0.x
            * logistic(zero_0_0.x);
      }
    }
    {
      let row = base_row + 1u;
      if (row < QUERY_ROWS) {
        act[row * C + c_0] = after[0u + c_0].y
          + projected_0_0.y
            * logistic(zero_0_0.y);
      }
    }
    {
      let row = base_row + 2u;
      if (row < QUERY_ROWS) {
        act[row * C + c_0] = after[0u + c_0].z
          + projected_0_0.z
            * logistic(zero_0_0.z);
      }
    }
    {
      let row = base_row + 3u;
      if (row < QUERY_ROWS) {
        act[row * C + c_0] = after[0u + c_0].w
          + projected_0_0.w
            * logistic(zero_0_0.w);
      }
    }
    {
      let row = base_row + 0u;
      if (row < QUERY_ROWS) {
        act[row * C + c_1] = after[0u + c_1].x
          + projected_1_0.x
            * logistic(zero_1_0.x);
      }
    }
    {
      let row = base_row + 1u;
      if (row < QUERY_ROWS) {
        act[row * C + c_1] = after[0u + c_1].y
          + projected_1_0.y
            * logistic(zero_1_0.y);
      }
    }
    {
      let row = base_row + 2u;
      if (row < QUERY_ROWS) {
        act[row * C + c_1] = after[0u + c_1].z
          + projected_1_0.z
            * logistic(zero_1_0.z);
      }
    }
    {
      let row = base_row + 3u;
      if (row < QUERY_ROWS) {
        act[row * C + c_1] = after[0u + c_1].w
          + projected_1_0.w
            * logistic(zero_1_0.w);
      }
    }
  }
}
