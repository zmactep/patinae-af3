const GRID_WIDTH: u32 = 32768u;
@group(0) @binding(0) var<storage, read_write> accumulator: array<f32>;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x + id.y * GRID_WIDTH * 64u;
  if (index >= min(arrayLength(&accumulator), arrayLength(&delta))) { return; }
  accumulator[index] = accumulator[index] + delta[index];
}
