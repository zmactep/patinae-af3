const PAIRS: u32 = (__N__u * __N__u);
const CHANNELS: u32 = 64u;
const GRID_WIDTH: u32 = 32768u;
const EPSILON: f32 = 0.00001;

const W_OUT_SCALE: u32 = 15232u;
const W_OUT_OFFSET: u32 = 15296u;

@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> summed: array<f32>;

@group(0) @binding(3) var<storage, read> repeat: array<f32>;

var<workgroup> w_scale: array<f32, 64>;
var<workgroup> w_offset: array<f32, 64>;

fn value_at(index: u32) -> f32 {
  return act[index];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  for (var c = lane; c < CHANNELS; c += 64u) {
    w_scale[c] = weights[W_OUT_SCALE + c];
    w_offset[c] = weights[W_OUT_OFFSET + c];
  }
  workgroupBarrier();
  let row = id.x + id.y * GRID_WIDTH * 64u;
  if (row >= PAIRS) { return; }
  let base = row * CHANNELS;

  var total = 0.0;
  var squares = 0.0;
  for (var c = 0u; c < CHANNELS; c += 1u) {
    let value = value_at(base + c);
    total += value;
    squares += value * value;
  }
  let mean = total / f32(CHANNELS);
  let variance = squares / f32(CHANNELS) - mean * mean;
  let inverse_std = inverseSqrt(variance + EPSILON);
  let rep = repeat[0];

  for (var c = 0u; c < CHANNELS; c += 1u) {
    summed[base + c] = ((value_at(base + c) - mean) * inverse_std * w_scale[c]
      + w_offset[c]) * rep;
  }
}
