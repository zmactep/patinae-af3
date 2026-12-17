@group(0) @binding(2) var<storage, read_write> wide: array<vec4<f32>>;

fn read_input(i: u32, conditional: bool) -> vec4<f32> { return x[i]; }

fn store(row: u32, col: u32, gate: vec4<f32>, value: vec4<f32>) {
  if (row < N) {
    wide[row * 384u + col] = gate / (vec4<f32>(1.0) + exp(-gate)) * value;
  }
}

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let row = g.x * 32u + l.y;
  let col = g.y * 8u + l.x;
  let gate = project(g.xy, l.xy, 768u, 3072u, 4427520u, vec4<f32>(0.0), false);
  let value = project(g.xy, l.xy, 768u, 3072u, 4427520u + 1536u, vec4<f32>(0.0), false);
  store(row, col, gate.a, value.a);
  store(row + 8u, col, gate.b, value.b);
  store(row + 16u, col, gate.c, value.c);
  store(row + 24u, col, gate.d, value.d);
}
