
const N: u32 = __TOKENS__u;
const CHANNELS: u32 = 384u;
const WIDTH: u32 = 384u;
const W_OUT: u32 = 590976u;

fn logistic(value: f32) -> f32 { return 1.0 / (1.0 + exp(-value)); }

@group(0) @binding(0) var<storage, read> gathered: array<f32>;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> gated: array<vec4<f32>, 384>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let token = (group.x / 6u) * 4u;
  if (token >= N) { return; }
  let local = local_id.x;
  for (var w = local; w < WIDTH; w += 64u) {
    var packed: vec4<f32>;
    {
      let row_0 = min(token + 0u, N - 1u);
      let index_0 = row_0 * WIDTH + w;
      packed.x = gathered[index_0] * logistic(gate[index_0]);
    }
    {
      let row_1 = min(token + 1u, N - 1u);
      let index_1 = row_1 * WIDTH + w;
      packed.y = gathered[index_1] * logistic(gate[index_1]);
    }
    {
      let row_2 = min(token + 2u, N - 1u);
      let index_2 = row_2 * WIDTH + w;
      packed.z = gathered[index_2] * logistic(gate[index_2]);
    }
    {
      let row_3 = min(token + 3u, N - 1u);
      let index_3 = row_3 * WIDTH + w;
      packed.w = gathered[index_3] * logistic(gate[index_3]);
    }
    gated[w] = packed;
  }
  workgroupBarrier();

  // Six disjoint workgroups cover the 384 output columns.
  {
    let c = (group.x % 6u) * 64u + local;
    var sum = vec4<f32>(0.0);
    for (var wi = 0u; wi < WIDTH; wi += 8u) {
      sum += gated[(wi + 0u)] * weights[W_OUT + (wi + 0u) * CHANNELS + c];

      sum += gated[(wi + 1u)] * weights[W_OUT + (wi + 1u) * CHANNELS + c];

      sum += gated[(wi + 2u)] * weights[W_OUT + (wi + 2u) * CHANNELS + c];

      sum += gated[(wi + 3u)] * weights[W_OUT + (wi + 3u) * CHANNELS + c];

      sum += gated[(wi + 4u)] * weights[W_OUT + (wi + 4u) * CHANNELS + c];

      sum += gated[(wi + 5u)] * weights[W_OUT + (wi + 5u) * CHANNELS + c];

      sum += gated[(wi + 6u)] * weights[W_OUT + (wi + 6u) * CHANNELS + c];

      sum += gated[(wi + 7u)] * weights[W_OUT + (wi + 7u) * CHANNELS + c];

    }
    if (token + 0u < N) {
      output[(token + 0u) * CHANNELS + c] += sum.x;
    }
    if (token + 1u < N) {
      output[(token + 1u) * CHANNELS + c] += sum.y;
    }
    if (token + 2u < N) {
      output[(token + 2u) * CHANNELS + c] += sum.z;
    }
    if (token + 3u < N) {
      output[(token + 3u) * CHANNELS + c] += sum.w;
    }
  }
}