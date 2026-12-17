const SEQUENCES: u32 = __DEPTH__u;
const TOKENS: u32 = __N__u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read> msa_mask: array<f32>;
@group(0) @binding(1) var<storage, read_write> key_mask: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let token = id.x;
  if (token >= TOKENS) { return; }
  var largest = 0.0;
  for (var s = 0u; s < SEQUENCES; s += 1u) {
    largest = max(largest, msa_mask[s * TOKENS + token]);
  }
  key_mask[token] = largest;
}
