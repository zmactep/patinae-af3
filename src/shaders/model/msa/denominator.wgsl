const SEQUENCES: u32 = __DEPTH__u;
const TOKENS: u32 = __N__u;
const GRID_WIDTH: u32 = 32768u;

@group(0) @binding(0) var<storage, read> msa_mask: array<f32>;
@group(0) @binding(1) var<storage, read_write> counts: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x + id.y * GRID_WIDTH * 64u;
  if (slot >= TOKENS * TOKENS) { return; }
  let i = slot / TOKENS;
  let j = slot % TOKENS;
  var total = 0.0;
  for (var s = 0u; s < SEQUENCES; s += 1u) {
    total += msa_mask[s * TOKENS + i] * msa_mask[s * TOKENS + j];
  }
  counts[slot] = total;
}
