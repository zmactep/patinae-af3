@group(0) @binding(2) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> gate: array<vec4<f32>>;

fn read_input(i: u32, conditional: bool) -> vec4<f32> { return x[i]; }

fn store(row: u32, col: u32, kind: u32, result: vec4<f32>) {
  if (row >= N) { return; }
  switch kind {
    case 0u: { q[row * 192u + col] = result; }
    case 1u: {
      // Adjacent attention lanes consume adjacent keys.
      let at = col * 4u * N + row;
      k[at] = result.x;
      k[at + N] = result.y;
      k[at + 2u*N] = result.z;
      k[at + 3u*N] = result.w;
    }
    case 2u: { v[(col / 12u * N + row) * 12u + col % 12u] = result; }
    default: { gate[row * 192u + col] = result; }
  }
}

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let row = g.x * 32u + l.y;
  let col = g.y * 8u + l.x;
  let base = vec4<u32>(590976u, 1181568u, 1771392u, 2361216u);
  let bias = select(vec4<f32>(0.0), weights[1180800u / 4u + col], g.z == 0u);
  let p = project(g.xy, l.xy, 768u, 768u, base[g.z], bias, false);
  store(row, col, g.z, p.a);
  store(row + 8u, col, g.z, p.b);
  store(row + 16u, col, g.z, p.c);
  store(row + 24u, col, g.z, p.d);
}
