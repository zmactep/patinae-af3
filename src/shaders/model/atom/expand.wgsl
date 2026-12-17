const KEY_ROWS: u32 = __Q__u / 32u * __K__u;
const WIDTH: u32 = 128u;
const GRID_WIDTH: u32 = 32768u;

fn logistic(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn swish(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
fn relu(v: f32) -> f32 { return max(v, 0.0); }

const G_QK_IDX: u32 = 4u * __Q__u;
const G_QK_MASK: u32 = 4u * __Q__u + __KR__u;

@group(0) @binding(0) var<storage, read> k_atoms: array<f32>;
@group(0) @binding(1) var<storage, read> v_atoms: array<f32>;
@group(0) @binding(2) var<storage, read> gathers: array<i32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x + id.y * GRID_WIDTH * 64u;
  if (slot >= KEY_ROWS * WIDTH) { return; }
  let row = slot / WIDTH;
  let out = slot % WIDTH;
  var k_value = 0.0;
  var v_value = 0.0;
  if (gathers[G_QK_MASK + row] != 0) {
    let source = u32(max(gathers[G_QK_IDX + row], 0));
    k_value = k_atoms[source * WIDTH + out];
    v_value = v_atoms[source * WIDTH + out];
  }
  k[slot] = k_value;
  v[slot] = v_value;
}
