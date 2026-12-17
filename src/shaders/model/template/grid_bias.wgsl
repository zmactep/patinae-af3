const N: u32 = __N__u;
const PAIRS: u32 = (__N__u * __N__u);
const CHANNELS: u32 = 64u;
const HEADS: u32 = 4u;
const GRID_WIDTH: u32 = 32768u;
const W_BIAS: u32 = 128u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

const BIAS_KEYS: u32 = __N__u;
const BIAS_HEAD: u32 = (__N__u * __N__u);
@group(0) @binding(0) var<storage, read> normalized: array<f32>;

@group(0) @binding(1) var<storage, read> projection: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bias: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x + id.y * GRID_WIDTH * 64u;
  if (row >= PAIRS) { return; }

  let source = row;
  let base = source * CHANNELS;
  let destination = (row / N) * BIAS_KEYS + row % N;

  var total0 = vec4<f32>(0.0);
  for (var c0 = 0u; c0 < CHANNELS; c0 += 8u) {
    {
      let c = c0 + 0u;
      let value = normalized[base + c];
      let column = (W_BIAS + c * HEADS) / 4u;
      total0 += value * projection[column + 0u];
    }
    {
      let c = c0 + 1u;
      let value = normalized[base + c];
      let column = (W_BIAS + c * HEADS) / 4u;
      total0 += value * projection[column + 0u];
    }
    {
      let c = c0 + 2u;
      let value = normalized[base + c];
      let column = (W_BIAS + c * HEADS) / 4u;
      total0 += value * projection[column + 0u];
    }
    {
      let c = c0 + 3u;
      let value = normalized[base + c];
      let column = (W_BIAS + c * HEADS) / 4u;
      total0 += value * projection[column + 0u];
    }
    {
      let c = c0 + 4u;
      let value = normalized[base + c];
      let column = (W_BIAS + c * HEADS) / 4u;
      total0 += value * projection[column + 0u];
    }
    {
      let c = c0 + 5u;
      let value = normalized[base + c];
      let column = (W_BIAS + c * HEADS) / 4u;
      total0 += value * projection[column + 0u];
    }
    {
      let c = c0 + 6u;
      let value = normalized[base + c];
      let column = (W_BIAS + c * HEADS) / 4u;
      total0 += value * projection[column + 0u];
    }
    {
      let c = c0 + 7u;
      let value = normalized[base + c];
      let column = (W_BIAS + c * HEADS) / 4u;
      total0 += value * projection[column + 0u];
    }
  }
  bias[(0u) * BIAS_HEAD + destination] = total0.x;
  bias[(1u) * BIAS_HEAD + destination] = total0.y;
  bias[(2u) * BIAS_HEAD + destination] = total0.z;
  bias[(3u) * BIAS_HEAD + destination] = total0.w;
}
