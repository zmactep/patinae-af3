
const PAIRS: u32 = __PAIRS__u;
const CHANNELS: u32 = 128u;
const HEADS: u32 = 16u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;
const W_SCALE: u32 = 0u;
const W_OFFSET: u32 = 128u;
const W_PROJECT: u32 = 256u;

@group(0) @binding(0) var<storage, read> pair: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
// ...as vec4, which is why W_PROJECT and HEADS must both be multiples of four.
@group(0) @binding(2) var<storage, read> projection: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;


@group(0) @binding(4) var<uniform> region: vec4<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x + id.y * GRID_WIDTH * 64u;
  if (row >= region.y) { return; }
  let base = row * CHANNELS;
  var total = 0.0;
  var squares = 0.0;
  for (var c0 = 0u; c0 < CHANNELS; c0 += 8u) {
    {
      let value = pair[base + c0 + 0u];
      total += value;
      squares += value * value;
    }
    {
      let value = pair[base + c0 + 1u];
      total += value;
      squares += value * value;
    }
    {
      let value = pair[base + c0 + 2u];
      total += value;
      squares += value * value;
    }
    {
      let value = pair[base + c0 + 3u];
      total += value;
      squares += value * value;
    }
    {
      let value = pair[base + c0 + 4u];
      total += value;
      squares += value * value;
    }
    {
      let value = pair[base + c0 + 5u];
      total += value;
      squares += value * value;
    }
    {
      let value = pair[base + c0 + 6u];
      total += value;
      squares += value * value;
    }
    {
      let value = pair[base + c0 + 7u];
      total += value;
      squares += value * value;
    }
  }
  let mean = total / f32(CHANNELS);
  let variance = squares / f32(CHANNELS) - mean * mean;
  let inverse_std = inverseSqrt(variance + EPSILON);
  var sum0 = vec4<f32>(0.0);
    var sum1 = vec4<f32>(0.0);
    var sum2 = vec4<f32>(0.0);
    var sum3 = vec4<f32>(0.0);
  for (var c0 = 0u; c0 < CHANNELS; c0 += 8u) {
    {
      let c = c0 + 0u;
      // ...normalised once, used by every head.
      let value = (pair[base + c] - mean) * inverse_std * weights[W_SCALE + c]
        + weights[W_OFFSET + c];
      let column = (W_PROJECT + c * HEADS) / 4u;
      sum0 += value * projection[column + 0u];
    sum1 += value * projection[column + 1u];
    sum2 += value * projection[column + 2u];
    sum3 += value * projection[column + 3u];
    }
    {
      let c = c0 + 1u;
      // ...normalised once, used by every head.
      let value = (pair[base + c] - mean) * inverse_std * weights[W_SCALE + c]
        + weights[W_OFFSET + c];
      let column = (W_PROJECT + c * HEADS) / 4u;
      sum0 += value * projection[column + 0u];
    sum1 += value * projection[column + 1u];
    sum2 += value * projection[column + 2u];
    sum3 += value * projection[column + 3u];
    }
    {
      let c = c0 + 2u;
      // ...normalised once, used by every head.
      let value = (pair[base + c] - mean) * inverse_std * weights[W_SCALE + c]
        + weights[W_OFFSET + c];
      let column = (W_PROJECT + c * HEADS) / 4u;
      sum0 += value * projection[column + 0u];
    sum1 += value * projection[column + 1u];
    sum2 += value * projection[column + 2u];
    sum3 += value * projection[column + 3u];
    }
    {
      let c = c0 + 3u;
      // ...normalised once, used by every head.
      let value = (pair[base + c] - mean) * inverse_std * weights[W_SCALE + c]
        + weights[W_OFFSET + c];
      let column = (W_PROJECT + c * HEADS) / 4u;
      sum0 += value * projection[column + 0u];
    sum1 += value * projection[column + 1u];
    sum2 += value * projection[column + 2u];
    sum3 += value * projection[column + 3u];
    }
    {
      let c = c0 + 4u;
      // ...normalised once, used by every head.
      let value = (pair[base + c] - mean) * inverse_std * weights[W_SCALE + c]
        + weights[W_OFFSET + c];
      let column = (W_PROJECT + c * HEADS) / 4u;
      sum0 += value * projection[column + 0u];
    sum1 += value * projection[column + 1u];
    sum2 += value * projection[column + 2u];
    sum3 += value * projection[column + 3u];
    }
    {
      let c = c0 + 5u;
      // ...normalised once, used by every head.
      let value = (pair[base + c] - mean) * inverse_std * weights[W_SCALE + c]
        + weights[W_OFFSET + c];
      let column = (W_PROJECT + c * HEADS) / 4u;
      sum0 += value * projection[column + 0u];
    sum1 += value * projection[column + 1u];
    sum2 += value * projection[column + 2u];
    sum3 += value * projection[column + 3u];
    }
    {
      let c = c0 + 6u;
      // ...normalised once, used by every head.
      let value = (pair[base + c] - mean) * inverse_std * weights[W_SCALE + c]
        + weights[W_OFFSET + c];
      let column = (W_PROJECT + c * HEADS) / 4u;
      sum0 += value * projection[column + 0u];
    sum1 += value * projection[column + 1u];
    sum2 += value * projection[column + 2u];
    sum3 += value * projection[column + 3u];
    }
    {
      let c = c0 + 7u;
      // ...normalised once, used by every head.
      let value = (pair[base + c] - mean) * inverse_std * weights[W_SCALE + c]
        + weights[W_OFFSET + c];
      let column = (W_PROJECT + c * HEADS) / 4u;
      sum0 += value * projection[column + 0u];
    sum1 += value * projection[column + 1u];
    sum2 += value * projection[column + 2u];
    sum3 += value * projection[column + 3u];
    }
  }
  logits[(0u) * PAIRS + region.z + row] = sum0.x;
  logits[(1u) * PAIRS + region.z + row] = sum0.y;
  logits[(2u) * PAIRS + region.z + row] = sum0.z;
  logits[(3u) * PAIRS + region.z + row] = sum0.w;
    logits[(4u) * PAIRS + region.z + row] = sum1.x;
  logits[(5u) * PAIRS + region.z + row] = sum1.y;
  logits[(6u) * PAIRS + region.z + row] = sum1.z;
  logits[(7u) * PAIRS + region.z + row] = sum1.w;
    logits[(8u) * PAIRS + region.z + row] = sum2.x;
  logits[(9u) * PAIRS + region.z + row] = sum2.y;
  logits[(10u) * PAIRS + region.z + row] = sum2.z;
  logits[(11u) * PAIRS + region.z + row] = sum2.w;
    logits[(12u) * PAIRS + region.z + row] = sum3.x;
  logits[(13u) * PAIRS + region.z + row] = sum3.y;
  logits[(14u) * PAIRS + region.z + row] = sum3.z;
  logits[(15u) * PAIRS + region.z + row] = sum3.w;
}