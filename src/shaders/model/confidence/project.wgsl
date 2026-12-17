const TOKENS: u32 = __N__u;
const C_Z: u32 = 128u;
const TARGET_WIDTH: u32 = 447u;
const GRID_WIDTH: u32 = 32768u;

const W_LEFT: u32 = 0u;
const W_RIGHT: u32 = 57216u;

@group(0) @binding(0) var<storage, read> target_feat: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> left: array<f32>;
@group(0) @binding(3) var<storage, read_write> right: array<f32>;

var<workgroup> tf_row: array<f32, 447>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let token = group.x + group.y * GRID_WIDTH;
  if (token >= TOKENS) { return; }
  let local = local_id.x;
  let tf_base = token * TARGET_WIDTH;
  for (var f = local; f < TARGET_WIDTH; f += 64u) {
    tf_row[f] = target_feat[tf_base + f];
  }
  workgroupBarrier();
  var l0 = 0.0; var r0 = 0.0;
  var l1 = 0.0; var r1 = 0.0;
  for (var f = 0u; f < TARGET_WIDTH; f += 1u) {
    let feature = tf_row[f];
    let wl_base = W_LEFT + f * C_Z + local;
    let wr_base = W_RIGHT + f * C_Z + local;
    l0 += feature * weights[wl_base + 0u]; r0 += feature * weights[wr_base + 0u];
    l1 += feature * weights[wl_base + 64u]; r1 += feature * weights[wr_base + 64u];
  }
  let out_base = token * C_Z + local;
  left[out_base + 0u] = l0; right[out_base + 0u] = r0;
  left[out_base + 64u] = l1; right[out_base + 64u] = r1;
}
