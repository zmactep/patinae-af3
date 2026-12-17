
const ROWS: u32 = __TOKENS__u;
const CHANNELS: u32 = 384u;
const WORKGROUP: u32 = 128u;
const TILE: u32 = 4u;

const EPSILON: f32 = 0.00001;
const W_SCALE: u32 = 0u;
const W_OFFSET: u32 = 384u;

// Twelve groups share four rows of input, each producing 128 hidden
// channels. The following dispatch consumes this tile from scratch A.
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;

var<workgroup> normalized: array<vec4<f32>, 384>;
@group(0) @binding(2) var<storage, read_write> gated: array<vec4<f32>>;
var<workgroup> reduce_a: array<vec4<f32>, 128>;
var<workgroup> reduce_b: array<vec4<f32>, 128>;
fn swish(value: vec4<f32>) -> vec4<f32> { return value / (vec4<f32>(1.0) + exp(-value)); }

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let base_row = group.x * TILE;
  if (base_row >= ROWS) { return; }
  let local = local_id.x;

  let c_ln_0 = local + 0u;
  let scale_ln_0 = weights[W_SCALE + c_ln_0];
  let offset_ln_0 = weights[W_OFFSET + c_ln_0];
    let c_ln_1 = local + 128u;
  let scale_ln_1 = weights[W_SCALE + c_ln_1];
  let offset_ln_1 = weights[W_OFFSET + c_ln_1];
    let c_ln_2 = local + 256u;
  let scale_ln_2 = weights[W_SCALE + c_ln_2];
  let offset_ln_2 = weights[W_OFFSET + c_ln_2];
  {
    let row_0_0 = min(base_row + 0u, ROWS - 1u);
    let base_0_0 = row_0_0 * CHANNELS;
    let row_0_1 = min(base_row + 1u, ROWS - 1u);
    let base_0_1 = row_0_1 * CHANNELS;
    let row_0_2 = min(base_row + 2u, ROWS - 1u);
    let base_0_2 = row_0_2 * CHANNELS;
    let row_0_3 = min(base_row + 3u, ROWS - 1u);
    let base_0_3 = row_0_3 * CHANNELS;
    var in_0_0: vec4<f32>;
    in_0_0.x = input[base_0_0 + c_ln_0];
    in_0_0.y = input[base_0_1 + c_ln_0];
    in_0_0.z = input[base_0_2 + c_ln_0];
    in_0_0.w = input[base_0_3 + c_ln_0];
    var in_1_0: vec4<f32>;
    in_1_0.x = input[base_0_0 + c_ln_1];
    in_1_0.y = input[base_0_1 + c_ln_1];
    in_1_0.z = input[base_0_2 + c_ln_1];
    in_1_0.w = input[base_0_3 + c_ln_1];
    var in_2_0: vec4<f32>;
    in_2_0.x = input[base_0_0 + c_ln_2];
    in_2_0.y = input[base_0_1 + c_ln_2];
    in_2_0.z = input[base_0_2 + c_ln_2];
    in_2_0.w = input[base_0_3 + c_ln_2];
    var total_0 = in_0_0;
    var sq_total_0 = in_0_0 * in_0_0;
    total_0 += in_1_0;
    sq_total_0 += in_1_0 * in_1_0;
    total_0 += in_2_0;
    sq_total_0 += in_2_0 * in_2_0;
    reduce_a[local] = total_0;
    reduce_b[local] = sq_total_0;
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride >>= 1u) {
      if (local < stride) {
        reduce_a[local] += reduce_a[local + stride];
        reduce_b[local] += reduce_b[local + stride];
      }
      workgroupBarrier();
    }
    let mean_0 = reduce_a[0] / vec4<f32>(f32(CHANNELS));
    let variance_0 = reduce_b[0] / vec4<f32>(f32(CHANNELS)) - mean_0 * mean_0;
    let inv_std_0 = inverseSqrt(variance_0 + vec4<f32>(EPSILON));
    {
      let packed_0_0 = (in_0_0 - mean_0) * inv_std_0 * scale_ln_0 + offset_ln_0;
      normalized[0u + c_ln_0] = packed_0_0;
    }
    {
      let packed_1_0 = (in_1_0 - mean_0) * inv_std_0 * scale_ln_1 + offset_ln_1;
      normalized[0u + c_ln_1] = packed_1_0;
    }
    {
      let packed_2_0 = (in_2_0 - mean_0) * inv_std_0 * scale_ln_2 + offset_ln_2;
      normalized[0u + c_ln_2] = packed_2_0;
    }
    workgroupBarrier();
  }
  let channel = group.y * 128u + local;
  var gate = vec4<f32>(0.);
  var value = vec4<f32>(0.);
  for (var c = 0u; c < CHANNELS; c += 8u) {
    {
    let source = normalized[(c + 0u)];
    let at = 768u + (c + 0u) * 3072u + channel;
    gate += source * weights[at];
    value += source * weights[at + 1536u];
    }
    {
    let source = normalized[(c + 1u)];
    let at = 768u + (c + 1u) * 3072u + channel;
    gate += source * weights[at];
    value += source * weights[at + 1536u];
    }
    {
    let source = normalized[(c + 2u)];
    let at = 768u + (c + 2u) * 3072u + channel;
    gate += source * weights[at];
    value += source * weights[at + 1536u];
    }
    {
    let source = normalized[(c + 3u)];
    let at = 768u + (c + 3u) * 3072u + channel;
    gate += source * weights[at];
    value += source * weights[at + 1536u];
    }
    {
    let source = normalized[(c + 4u)];
    let at = 768u + (c + 4u) * 3072u + channel;
    gate += source * weights[at];
    value += source * weights[at + 1536u];
    }
    {
    let source = normalized[(c + 5u)];
    let at = 768u + (c + 5u) * 3072u + channel;
    gate += source * weights[at];
    value += source * weights[at + 1536u];
    }
    {
    let source = normalized[(c + 6u)];
    let at = 768u + (c + 6u) * 3072u + channel;
    gate += source * weights[at];
    value += source * weights[at + 1536u];
    }
    {
    let source = normalized[(c + 7u)];
    let at = 768u + (c + 7u) * 3072u + channel;
    gate += source * weights[at];
    value += source * weights[at + 1536u];
    }
  }
  gated[group.x * 1536u + channel] = swish(gate) * value;
}
