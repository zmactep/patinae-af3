// A workgroup covers 32 query rows by 48 head channels. Each lane
// accumulates a 4 x 4 tile, in increasing key order.
const N = __N__u;
const TILES = (N + 3u) / 4u;
@group(0) @binding(0) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> scores: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> first_head: u32;
@group(0) @binding(3) var<storage, read_write> gathered: array<vec4<f32>>;

@compute @workgroup_size(12, 8)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let head = first_head + g.y;
  let tile = g.x * 8u + l.y;
  if (tile >= TILES) { return; }
  let start = (g.y * TILES + tile) * (N + 1u);
  let base = head * N * 12u + l.x;
  var a = vec4<f32>(0.0);
  var b = vec4<f32>(0.0);
  var c = vec4<f32>(0.0);
  var d = vec4<f32>(0.0);
  for (var j = 0u; j < N; j++) {
    let w = scores[start + j];
    let x = v[base + j * 12u];
    a += w.x * x;
    b += w.y * x;
    c += w.z * x;
    d += w.w * x;
  }
  let total = scores[start + N];
  let at = tile * 4u * 192u + head * 12u + l.x;
  gathered[at] = a / total.x;
  if (4u * tile + 1u < N) { gathered[at + 192u] = b / total.y; }
  if (4u * tile + 2u < N) { gathered[at + 384u] = c / total.z; }
  if (4u * tile + 3u < N) { gathered[at + 576u] = d / total.w; }
}
