@group(0) @binding(2) var<storage, read> cond: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> layout_info: vec4<u32>;

@group(0) @binding(5) var<storage, read> gate: array<vec4<f32>>;

fn read_input(i: u32, conditional: bool) -> vec4<f32> {
  if (conditional) { return cond[i]; }
  if (layout_info.x == 768u) { return x[i] * (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-gate[i]))); }
  return x[i];
}

fn store(row: u32, col: u32, value: vec4<f32>, zero: vec4<f32>) {
  if (row < N) {
    let at = row * 192u + col;
    act[at] += value / (vec4<f32>(1.0) + exp(-zero));
  }
}

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let row = g.x * 32u + l.y;
  let col = g.y * 8u + l.x;
  let value = project(g.xy, l.xy, layout_info.x, 768u, layout_info.y, vec4<f32>(0.0), false);
  let zero = project(g.xy, l.xy, 384u, 768u, layout_info.z, weights[layout_info.w / 4u + col], true);
  store(row, col, value.a, zero.a);
  store(row + 8u, col, value.b, zero.b);
  store(row + 16u, col, value.c, zero.c);
  store(row + 24u, col, value.d, zero.d);
}
