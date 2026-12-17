const TOKENS: u32 = __N__u;
const SEQUENCES: u32 = __DEPTH__u;
const C_M: u32 = 64u;
const GRID_WIDTH: u32 = 32768u;
const W_MSA: u32 = 148864u;

fn clamp_bin(value: i32, high: i32) -> i32 { return min(max(value, 0), high); }

@group(0) @binding(0) var<storage, read> codes: array<i32>;
@group(0) @binding(1) var<storage, read> deletions: array<f32>;
@group(0) @binding(2) var<storage, read> msa_from_target: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> msa: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x + id.y * GRID_WIDTH * 64u;
  if (row >= SEQUENCES * TOKENS) { return; }
  let token = row % TOKENS;
  let code = codes[row];
  let raw = deletions[row];
  let clamped = min(max(raw, 0.0), 1.0);

  let squashed = atan(raw / 3.0) * (2.0 / 3.141592653589793);
  for (var c = 0u; c < C_M; c += 1u) {
    var total = clamped * weights[W_MSA + 32u * C_M + c]
      + squashed * weights[W_MSA + 33u * C_M + c];
    if (code >= 0 && code < 32) {
      total += weights[W_MSA + u32(code) * C_M + c];
    }

    msa[row * C_M + c] = total + msa_from_target[token * C_M + c];
  }
}
