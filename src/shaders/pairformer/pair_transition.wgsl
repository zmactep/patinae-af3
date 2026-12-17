// Eight pair rows per workgroup. Each lane owns two adjacent channels.
// Both storage arrays use vec2 offsets into the original FP32 layout.
@group(0) @binding(0) var<storage, read_write> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> weights: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> region: vec2<u32>;

const WIDTH = 64u;                  // 128 channels
const HIDDEN = 256u;                // 512 hidden channels
const UP = 2u * WIDTH;              // after scale and bias
const DOWN = UP + 128u * (2u * HIDDEN);

var<workgroup> norm: array<vec4<f32>, 256>;
var<workgroup> gated: array<vec4<f32>, 256>;

// Two channels across four rows. Low and high refer to the first and
// second sets of four rows in the tile.
struct Rows {
  a: vec4<f32>,
  b: vec4<f32>,
}
struct Tile {
  low: Rows,
  high: Rows,
}
struct Projection {
  gate: Tile,
  value: Tile,
}

fn normalize(row: u32, lane: u32, start: u32) {
  let last = region.y - 1u;
  let a = input[min(row, last) * WIDTH + lane];
  let b = input[min(row + 1u, last) * WIDTH + lane];
  let c = input[min(row + 2u, last) * WIDTH + lane];
  let d = input[min(row + 3u, last) * WIDTH + lane];
  let x = vec4<f32>(a.x, b.x, c.x, d.x);
  let y = vec4<f32>(a.y, b.y, c.y, d.y);
  let col = start + 2u * lane;

  // Stage all 128 values and their squares before the first addition.
  // The reduction tree is unchanged even though we use only 64 lanes.
  norm[col] = x;
  norm[col + 1u] = y;
  gated[col] = x * x;
  gated[col + 1u] = y * y;
  workgroupBarrier();
  for (var stride = WIDTH; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      let i = start + lane;
      norm[i] += norm[i + stride];
      gated[i] += gated[i + stride];
    }
    workgroupBarrier();
  }
  let mean = norm[start] / 128.0;
  let inv = inverseSqrt(gated[start] / 128.0 - mean * mean + vec4<f32>(0.00001));
  workgroupBarrier();
  let scale = weights[lane];
  let bias = weights[WIDTH + lane];
  norm[col] = (x - mean) * inv * scale.x + bias.x;
  norm[col + 1u] = (y - mean) * inv * scale.y + bias.y;
}

fn accumulate(sum: Tile, x: vec4<f32>, y: vec4<f32>, w: vec2<f32>) -> Tile {
  return Tile(Rows(sum.low.a + x * w.x, sum.low.b + x * w.y),
              Rows(sum.high.a + y * w.x, sum.high.b + y * w.y));
}

fn up_step(sum: Projection, k: u32, column: u32) -> Projection {
  let x = norm[k];
  let y = norm[128u + k];
  let i = UP + k * (2u * HIDDEN) + column;
  return Projection(accumulate(sum.gate, x, y, weights[i]),
                    accumulate(sum.value, x, y, weights[i + HIDDEN]));
}

fn down_step(sum: Tile, k: u32, base: u32) -> Tile {
  return accumulate(sum, gated[k], gated[128u + k], weights[base + k * WIDTH]);
}

fn swish(v: vec4<f32>) -> vec4<f32> {
  return v / (vec4<f32>(1.0) + exp(-v));
}

fn residual(row: u32, lane: u32, sum: Rows) {
  for (var r = 0u; r < 4u; r++) {
    if (row + r < region.y) {
      input[(row + r) * WIDTH + lane] += vec2<f32>(sum.a[r], sum.b[r]);
    }
  }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let row = region.x + (group.x + group.y * 32768u) * 8u;
  if (row >= region.y) { return; }
  normalize(row, lane, 0u);
  normalize(row + 4u, lane, 128u);

  var sum: Tile;
  for (var chunk = 0u; chunk < HIDDEN; chunk += WIDTH) {
    // All normalized values must be visible and the previous chunk fully
    // consumed before the gated tile can be overwritten.
    workgroupBarrier();
    var p: Projection;
    let column = chunk + lane;
    for (var k = 0u; k < 128u; k += 4u) {
      p = up_step(p, k, column);
      p = up_step(p, k + 1u, column);
      p = up_step(p, k + 2u, column);
      p = up_step(p, k + 3u, column);
    }
    let col = 2u * lane;
    gated[col] = swish(p.gate.low.a) * p.value.low.a;
    gated[col + 1u] = swish(p.gate.low.b) * p.value.low.b;
    gated[col + 128u] = swish(p.gate.high.a) * p.value.high.a;
    gated[col + 129u] = swish(p.gate.high.b) * p.value.high.b;
    workgroupBarrier();
    let base = DOWN + chunk * 2u * WIDTH + lane;
    for (var k = 0u; k < 128u; k += 4u) {
      sum = down_step(sum, k, base);
      sum = down_step(sum, k + 1u, base);
      sum = down_step(sum, k + 2u, base);
      sum = down_step(sum, k + 3u, base);
    }
  }
  residual(row, lane, sum.low);
  residual(row + 4u, lane, sum.high);
}
