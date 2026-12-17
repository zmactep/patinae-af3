// A 32 x 32 output tile. Eight-channel strips are shared by all 64 lanes.
// The four accumulators advance along the original FP32 reduction axis.
const N: u32 = __N__u;
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> weights: array<vec4<f32>>;
var<workgroup> rows: array<vec4<f32>, 64>;
var<workgroup> columns: array<vec4<f32>, 64>;

struct Tile {
  a: vec4<f32>,
  b: vec4<f32>,
  c: vec4<f32>,
  d: vec4<f32>,
}

fn tile_step(acc: Tile, lane: vec2<u32>, i: u32) -> Tile {
  let w = columns[i * 8u + lane.x];
  let at = lane.y * 2u + i / 4u;
  let c = i % 4u;
  return Tile(acc.a + rows[at][c] * w, acc.b + rows[at + 16u][c] * w,
              acc.c + rows[at + 32u][c] * w, acc.d + rows[at + 48u][c] * w);
}

// width and stride count scalar channels. The matrix starts at offset floats.
fn project(group: vec2<u32>, lane: vec2<u32>, width: u32, stride: u32,
           offset: u32, initial: vec4<f32>, conditional: bool) -> Tile {
  var acc = Tile(initial, initial, initial, initial);
  let index = lane.y * 8u + lane.x;
  let row = min(group.x * 32u + index / 2u, N - 1u);
  let col = group.y * 8u + lane.x;
  for (var k = 0u; k < width; k += 8u) {
    workgroupBarrier();
    rows[index] = read_input(row * (width / 4u) + k / 4u + index % 2u, conditional);
    columns[index] = weights[offset / 4u + (k + lane.y) * (stride / 4u) + col];
    workgroupBarrier();
    acc = tile_step(acc, lane, 0u);
    acc = tile_step(acc, lane, 1u);
    acc = tile_step(acc, lane, 2u);
    acc = tile_step(acc, lane, 3u);
    acc = tile_step(acc, lane, 4u);
    acc = tile_step(acc, lane, 5u);
    acc = tile_step(acc, lane, 6u);
    acc = tile_step(acc, lane, 7u);
  }
  return acc;
}
