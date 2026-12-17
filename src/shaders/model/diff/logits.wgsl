const PAIRS: u32 = (__N__u * __N__u);
const C_PAIR: u32 = 128u;
const HEADS: u32 = 16u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 1.0e-5;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }
fn swish(value: f32) -> f32 { return value / (1.0 + exp(-value)); }

const PER_SUPER: u32 = 4u;
@group(0) @binding(0) var<storage, read> pair_cond: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> projection: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> logits_0: array<f32>;
@group(0) @binding(4) var<storage, read_write> logits_1: array<f32>;
@group(0) @binding(5) var<storage, read_write> logits_2: array<f32>;
@group(0) @binding(6) var<storage, read_write> logits_3: array<f32>;

@group(0) @binding(7) var<uniform> row_range: vec4<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = row_range.x + id.x + id.y * GRID_WIDTH * 64u;
  if (row >= row_range.y) { return; }
  let base = (row - row_range.x) * C_PAIR;
  var sum = 0.0;
  for (var c = 0u; c < C_PAIR; c += 1u) { sum += pair_cond[base + c]; }
  let mean = sum / f32(C_PAIR);
  var variance = 0.0;
  for (var c = 0u; c < C_PAIR; c += 1u) {
    let d = pair_cond[base + c] - mean;
    variance += d * d;
  }
  let inverse_std = inverseSqrt(variance / f32(C_PAIR) + EPSILON);
  var total_0_0 = vec4<f32>(0.0);
    var total_0_1 = vec4<f32>(0.0);
    var total_0_2 = vec4<f32>(0.0);
    var total_0_3 = vec4<f32>(0.0);
    var total_1_0 = vec4<f32>(0.0);
    var total_1_1 = vec4<f32>(0.0);
    var total_1_2 = vec4<f32>(0.0);
    var total_1_3 = vec4<f32>(0.0);
    var total_2_0 = vec4<f32>(0.0);
    var total_2_1 = vec4<f32>(0.0);
    var total_2_2 = vec4<f32>(0.0);
    var total_2_3 = vec4<f32>(0.0);
    var total_3_0 = vec4<f32>(0.0);
    var total_3_1 = vec4<f32>(0.0);
    var total_3_2 = vec4<f32>(0.0);
    var total_3_3 = vec4<f32>(0.0);
  var column = 0u;
  for (var c = 0u; c < C_PAIR; c += 1u) {
    let x = (pair_cond[base + c] - mean) * inverse_std * scale[c];
    total_0_0 += x * projection[column + 0u];
    total_0_1 += x * projection[column + 1u];
    total_0_2 += x * projection[column + 2u];
    total_0_3 += x * projection[column + 3u];
    total_1_0 += x * projection[column + 4u];
    total_1_1 += x * projection[column + 5u];
    total_1_2 += x * projection[column + 6u];
    total_1_3 += x * projection[column + 7u];
    total_2_0 += x * projection[column + 8u];
    total_2_1 += x * projection[column + 9u];
    total_2_2 += x * projection[column + 10u];
    total_2_3 += x * projection[column + 11u];
    total_3_0 += x * projection[column + 12u];
    total_3_1 += x * projection[column + 13u];
    total_3_2 += x * projection[column + 14u];
    total_3_3 += x * projection[column + 15u];
    column += (PER_SUPER * HEADS) / 4u;
  }

  logits_0[(0u) * PAIRS + row] = total_0_0.x;
    logits_0[(1u) * PAIRS + row] = total_0_0.y;
    logits_0[(2u) * PAIRS + row] = total_0_0.z;
    logits_0[(3u) * PAIRS + row] = total_0_0.w;
    logits_0[(4u) * PAIRS + row] = total_0_1.x;
    logits_0[(5u) * PAIRS + row] = total_0_1.y;
    logits_0[(6u) * PAIRS + row] = total_0_1.z;
    logits_0[(7u) * PAIRS + row] = total_0_1.w;
    logits_0[(8u) * PAIRS + row] = total_0_2.x;
    logits_0[(9u) * PAIRS + row] = total_0_2.y;
    logits_0[(10u) * PAIRS + row] = total_0_2.z;
    logits_0[(11u) * PAIRS + row] = total_0_2.w;
    logits_0[(12u) * PAIRS + row] = total_0_3.x;
    logits_0[(13u) * PAIRS + row] = total_0_3.y;
    logits_0[(14u) * PAIRS + row] = total_0_3.z;
    logits_0[(15u) * PAIRS + row] = total_0_3.w;
    logits_1[(0u) * PAIRS + row] = total_1_0.x;
    logits_1[(1u) * PAIRS + row] = total_1_0.y;
    logits_1[(2u) * PAIRS + row] = total_1_0.z;
    logits_1[(3u) * PAIRS + row] = total_1_0.w;
    logits_1[(4u) * PAIRS + row] = total_1_1.x;
    logits_1[(5u) * PAIRS + row] = total_1_1.y;
    logits_1[(6u) * PAIRS + row] = total_1_1.z;
    logits_1[(7u) * PAIRS + row] = total_1_1.w;
    logits_1[(8u) * PAIRS + row] = total_1_2.x;
    logits_1[(9u) * PAIRS + row] = total_1_2.y;
    logits_1[(10u) * PAIRS + row] = total_1_2.z;
    logits_1[(11u) * PAIRS + row] = total_1_2.w;
    logits_1[(12u) * PAIRS + row] = total_1_3.x;
    logits_1[(13u) * PAIRS + row] = total_1_3.y;
    logits_1[(14u) * PAIRS + row] = total_1_3.z;
    logits_1[(15u) * PAIRS + row] = total_1_3.w;
    logits_2[(0u) * PAIRS + row] = total_2_0.x;
    logits_2[(1u) * PAIRS + row] = total_2_0.y;
    logits_2[(2u) * PAIRS + row] = total_2_0.z;
    logits_2[(3u) * PAIRS + row] = total_2_0.w;
    logits_2[(4u) * PAIRS + row] = total_2_1.x;
    logits_2[(5u) * PAIRS + row] = total_2_1.y;
    logits_2[(6u) * PAIRS + row] = total_2_1.z;
    logits_2[(7u) * PAIRS + row] = total_2_1.w;
    logits_2[(8u) * PAIRS + row] = total_2_2.x;
    logits_2[(9u) * PAIRS + row] = total_2_2.y;
    logits_2[(10u) * PAIRS + row] = total_2_2.z;
    logits_2[(11u) * PAIRS + row] = total_2_2.w;
    logits_2[(12u) * PAIRS + row] = total_2_3.x;
    logits_2[(13u) * PAIRS + row] = total_2_3.y;
    logits_2[(14u) * PAIRS + row] = total_2_3.z;
    logits_2[(15u) * PAIRS + row] = total_2_3.w;
    logits_3[(0u) * PAIRS + row] = total_3_0.x;
    logits_3[(1u) * PAIRS + row] = total_3_0.y;
    logits_3[(2u) * PAIRS + row] = total_3_0.z;
    logits_3[(3u) * PAIRS + row] = total_3_0.w;
    logits_3[(4u) * PAIRS + row] = total_3_1.x;
    logits_3[(5u) * PAIRS + row] = total_3_1.y;
    logits_3[(6u) * PAIRS + row] = total_3_1.z;
    logits_3[(7u) * PAIRS + row] = total_3_1.w;
    logits_3[(8u) * PAIRS + row] = total_3_2.x;
    logits_3[(9u) * PAIRS + row] = total_3_2.y;
    logits_3[(10u) * PAIRS + row] = total_3_2.z;
    logits_3[(11u) * PAIRS + row] = total_3_2.w;
    logits_3[(12u) * PAIRS + row] = total_3_3.x;
    logits_3[(13u) * PAIRS + row] = total_3_3.y;
    logits_3[(14u) * PAIRS + row] = total_3_3.z;
    logits_3[(15u) * PAIRS + row] = total_3_3.w;
}
