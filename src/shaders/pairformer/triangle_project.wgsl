
const L: u32 = __TOKENS__u;
const CZ: u32 = 128u;
const CH: u32 = 128u;
// 🔴 THE NORMALISED BUFFERS ARE STORED IN PAIRS, SO THEIR ROW STRIDE ROUNDS UP.
// A lane owns both channels of a word, which is what lets one shader serve the
// packed f16 store and the f32 one; an ODD channel count has a half-used last
// word, and the row stride is the rounded-up count and not the count. Reading
// them at row * CZ instead cost the OpenFold fixture - cZ 7 - its last
// channel AND aligned every row one channel early: 8.26e-2 against a 1e-5
// bound, on a kernel three AlphaFold fixtures at cZ 128 passed. Every shipped
// width is even, where these are equal and the shader is unchanged.
const CZ_STRIDE: u32 = 128u;
const CH_STRIDE: u32 = 128u;
// 🔴 THE PROJECTIONS' OWN, BECAUSE IT HAS TO BE FORCEABLE. Exceeding 65535 row
// tiles needs about 1450 residues, and the contraction is O(n^3) - no CPU
// reference can follow a differential at that size, so the z path could only
// ever be checked by folding a real 1500-mer and hoping. Lowering this instead
// puts group.z > 0 at 68 residues, where the reference is a few milliseconds.
const PROJECT_GRID_WIDTH: u32 = 32768u;
const W_LINEARZWEIGHT: u32 = 66560u;
const W_LINEARZBIAS: u32 = 82944u;
const W_LINEARGWEIGHT: u32 = 83072u;
const W_LINEARGBIAS: u32 = 99456u;

fn logistic(value: f32) -> f32 {
  return 1.0 / (1.0 + exp(-value));
}

const TILE_ROWS: u32 = 64u;
const TILE_COLUMNS: u32 = 64u;

@group(0) @binding(0) var<storage, read> z: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;


var<workgroup> tile_x: array<vec4<f32>, 256>;
var<workgroup> tile_z: array<vec4<f32>, 256>;
// 🔴 ONE vec2 A CELL, NOT TWO SCALAR ARRAYS - the same argument projectAB
// makes with four matrices and a vec4. The output projection and its gate are
// contracted at the SAME (k, output channel) cell, so their two weights are
// always wanted together: packed, the inner loop reads them in one instruction
// and accumulates them in one multiply-add instead of two. Scalar, this kernel
// spent two source reads, four weight reads and sixteen multiply-adds a step of
// k to buy sixteen products - 0.73 useful operations an instruction, against
// projectAB's 2.9 on the same shape, and it showed: 672 GFLOP/s where the
// projection that feeds it runs at 977.
var<workgroup> tile_weight: array<vec2<f32>, 1024>;

fn store_output(row: u32, out_channel: u32, cell: vec2<f32>) {
  output[row * CZ + out_channel] += cell.x * logistic(cell.y);
}

@group(0) @binding(4) var<uniform> region: vec4<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
) {
  // 🔴 THE ROW TILE IS SPREAD OVER y AND z, because a dispatch is at most
  // 65535 workgroups in ANY dimension and there are n^2 pair rows. At 1566
  // residues that is 2.45M rows, 76637 tiles of 32, and the browser refuses the
  // pass: "Dispatch workgroup count Y (76637) exceeds max compute workgroups
  // per dimension (65535)". Every other pass in the track already folded
  // through a linear grid; these two divided by the tile and dispatched the
  // quotient raw.
  //
  // With a single z slice this is exactly group.y, so a caller that has not
  // been taught to fold is unchanged.
  let row0 = (group.y + group.z * PROJECT_GRID_WIDTH) * TILE_ROWS + local.y;
  let channel0 = group.x * TILE_COLUMNS + local.x;
  let tile_index = local.y * 16u + local.x;
  let full_rows = row0 + 48u < region.y;
  let sx_base0 = row0 * CH_STRIDE + local.x;
  let sz_base0 = row0 * CZ_STRIDE + local.x;
  // ...the projection contracts over CH and the gate over CZ, on the same
  // output channel, so one accumulator a cell carries both: x is the
  // projection, y the gate.
  let out_col_0 = channel0 + 0u;
  let w_slot_0 = local.y * TILE_COLUMNS + local.x + 0u;
  let wz_base_0 = W_LINEARZWEIGHT + out_col_0 * CH + local.y;
  let wg_base_0 = W_LINEARGWEIGHT + out_col_0 * CZ + local.y;
  let bias_0 = vec2<f32>(
      weights[W_LINEARZBIAS + out_col_0],
      weights[W_LINEARGBIAS + out_col_0]);
  var acc_0_0 = bias_0;
  var acc_1_0 = bias_0;
  var acc_2_0 = bias_0;
  var acc_3_0 = bias_0;
  let out_col_1 = channel0 + 16u;
  let w_slot_1 = local.y * TILE_COLUMNS + local.x + 16u;
  let wz_base_1 = W_LINEARZWEIGHT + out_col_1 * CH + local.y;
  let wg_base_1 = W_LINEARGWEIGHT + out_col_1 * CZ + local.y;
  let bias_1 = vec2<f32>(
      weights[W_LINEARZBIAS + out_col_1],
      weights[W_LINEARGBIAS + out_col_1]);
  var acc_0_1 = bias_1;
  var acc_1_1 = bias_1;
  var acc_2_1 = bias_1;
  var acc_3_1 = bias_1;
  let out_col_2 = channel0 + 32u;
  let w_slot_2 = local.y * TILE_COLUMNS + local.x + 32u;
  let wz_base_2 = W_LINEARZWEIGHT + out_col_2 * CH + local.y;
  let wg_base_2 = W_LINEARGWEIGHT + out_col_2 * CZ + local.y;
  let bias_2 = vec2<f32>(
      weights[W_LINEARZBIAS + out_col_2],
      weights[W_LINEARGBIAS + out_col_2]);
  var acc_0_2 = bias_2;
  var acc_1_2 = bias_2;
  var acc_2_2 = bias_2;
  var acc_3_2 = bias_2;
  let out_col_3 = channel0 + 48u;
  let w_slot_3 = local.y * TILE_COLUMNS + local.x + 48u;
  let wz_base_3 = W_LINEARZWEIGHT + out_col_3 * CH + local.y;
  let wg_base_3 = W_LINEARGWEIGHT + out_col_3 * CZ + local.y;
  let bias_3 = vec2<f32>(
      weights[W_LINEARZBIAS + out_col_3],
      weights[W_LINEARGBIAS + out_col_3]);
  var acc_0_3 = bias_3;
  var acc_1_3 = bias_3;
  var acc_2_3 = bias_3;
  var acc_3_3 = bias_3;
  for (var k0 = 0u; k0 < max(CH, CZ); k0 += 16u) {
    let source_k = k0 + local.x;
    var staged_x = vec4<f32>(0.0);
    var staged_z = vec4<f32>(0.0);
    if (full_rows) {
      let sx0 = sx_base0 + k0;
      let sz0 = sz_base0 + k0;
      staged_x.x = x[sx0 + 0u * CH_STRIDE];
      staged_x.y = x[sx0 + 16u * CH_STRIDE];
      staged_x.z = x[sx0 + 32u * CH_STRIDE];
      staged_x.w = x[sx0 + 48u * CH_STRIDE];
      staged_z.x = z[sz0 + 0u * CZ_STRIDE];
      staged_z.y = z[sz0 + 16u * CZ_STRIDE];
      staged_z.z = z[sz0 + 32u * CZ_STRIDE];
      staged_z.w = z[sz0 + 48u * CZ_STRIDE];
    } else {
      {
        let row = row0 + 0u;
        if (row < region.y) {
          staged_x.x = x[row * CH_STRIDE + source_k];
          staged_z.x = z[row * CZ_STRIDE + source_k];
        }
      }
      {
        let row = row0 + 16u;
        if (row < region.y) {
          staged_x.y = x[row * CH_STRIDE + source_k];
          staged_z.y = z[row * CZ_STRIDE + source_k];
        }
      }
      {
        let row = row0 + 32u;
        if (row < region.y) {
          staged_x.z = x[row * CH_STRIDE + source_k];
          staged_z.z = z[row * CZ_STRIDE + source_k];
        }
      }
      {
        let row = row0 + 48u;
        if (row < region.y) {
          staged_x.w = x[row * CH_STRIDE + source_k];
          staged_z.w = z[row * CZ_STRIDE + source_k];
        }
      }
    }
    tile_x[tile_index] = staged_x;
    tile_z[tile_index] = staged_z;
    {
      let projection_w = weights[wz_base_0 + k0];
      let gate_w = weights[wg_base_0 + k0];
      tile_weight[w_slot_0] = vec2<f32>(projection_w, gate_w);
    }
    {
      let projection_w = weights[wz_base_1 + k0];
      let gate_w = weights[wg_base_1 + k0];
      tile_weight[w_slot_1] = vec2<f32>(projection_w, gate_w);
    }
    {
      let projection_w = weights[wz_base_2 + k0];
      let gate_w = weights[wg_base_2 + k0];
      tile_weight[w_slot_2] = vec2<f32>(projection_w, gate_w);
    }
    {
      let projection_w = weights[wz_base_3 + k0];
      let gate_w = weights[wg_base_3 + k0];
      tile_weight[w_slot_3] = vec2<f32>(projection_w, gate_w);
    }
    workgroupBarrier();
    {
      let xs = tile_x[local.y * 16u + 0u];
      let zs = tile_z[local.y * 16u + 0u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[0u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[16u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[32u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[48u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 1u];
      let zs = tile_z[local.y * 16u + 1u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[64u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[80u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[96u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[112u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 2u];
      let zs = tile_z[local.y * 16u + 2u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[128u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[144u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[160u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[176u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 3u];
      let zs = tile_z[local.y * 16u + 3u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[192u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[208u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[224u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[240u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 4u];
      let zs = tile_z[local.y * 16u + 4u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[256u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[272u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[288u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[304u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 5u];
      let zs = tile_z[local.y * 16u + 5u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[320u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[336u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[352u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[368u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 6u];
      let zs = tile_z[local.y * 16u + 6u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[384u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[400u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[416u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[432u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 7u];
      let zs = tile_z[local.y * 16u + 7u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[448u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[464u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[480u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[496u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 8u];
      let zs = tile_z[local.y * 16u + 8u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[512u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[528u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[544u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[560u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 9u];
      let zs = tile_z[local.y * 16u + 9u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[576u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[592u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[608u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[624u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 10u];
      let zs = tile_z[local.y * 16u + 10u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[640u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[656u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[672u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[688u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 11u];
      let zs = tile_z[local.y * 16u + 11u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[704u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[720u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[736u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[752u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 12u];
      let zs = tile_z[local.y * 16u + 12u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[768u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[784u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[800u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[816u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 13u];
      let zs = tile_z[local.y * 16u + 13u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[832u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[848u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[864u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[880u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 14u];
      let zs = tile_z[local.y * 16u + 14u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[896u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[912u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[928u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[944u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    {
      let xs = tile_x[local.y * 16u + 15u];
      let zs = tile_z[local.y * 16u + 15u];
      let xz0 = vec2<f32>(xs.x, zs.x);
      let xz1 = vec2<f32>(xs.y, zs.y);
      let xz2 = vec2<f32>(xs.z, zs.z);
      let xz3 = vec2<f32>(xs.w, zs.w);
      {
        let packed = tile_weight[960u + local.x];
        acc_0_0 += xz0 * packed;
      acc_1_0 += xz1 * packed;
      acc_2_0 += xz2 * packed;
      acc_3_0 += xz3 * packed;
      }
      {
        let packed = tile_weight[976u + local.x];
        acc_0_1 += xz0 * packed;
      acc_1_1 += xz1 * packed;
      acc_2_1 += xz2 * packed;
      acc_3_1 += xz3 * packed;
      }
      {
        let packed = tile_weight[992u + local.x];
        acc_0_2 += xz0 * packed;
      acc_1_2 += xz1 * packed;
      acc_2_2 += xz2 * packed;
      acc_3_2 += xz3 * packed;
      }
      {
        let packed = tile_weight[1008u + local.x];
        acc_0_3 += xz0 * packed;
      acc_1_3 += xz1 * packed;
      acc_2_3 += xz2 * packed;
      acc_3_3 += xz3 * packed;
      }
    }
    workgroupBarrier();
  }
  {
    let row = row0 + 0u;
    if (row < region.y) {
      {
        let out_channel = channel0 + 0u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_0_0));
        }
      }
      {
        let out_channel = channel0 + 16u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_0_1));
        }
      }
      {
        let out_channel = channel0 + 32u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_0_2));
        }
      }
      {
        let out_channel = channel0 + 48u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_0_3));
        }
      }
    }
  }
  {
    let row = row0 + 16u;
    if (row < region.y) {
      {
        let out_channel = channel0 + 0u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_1_0));
        }
      }
      {
        let out_channel = channel0 + 16u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_1_1));
        }
      }
      {
        let out_channel = channel0 + 32u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_1_2));
        }
      }
      {
        let out_channel = channel0 + 48u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_1_3));
        }
      }
    }
  }
  {
    let row = row0 + 32u;
    if (row < region.y) {
      {
        let out_channel = channel0 + 0u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_2_0));
        }
      }
      {
        let out_channel = channel0 + 16u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_2_1));
        }
      }
      {
        let out_channel = channel0 + 32u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_2_2));
        }
      }
      {
        let out_channel = channel0 + 48u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_2_3));
        }
      }
    }
  }
  {
    let row = row0 + 48u;
    if (row < region.y) {
      {
        let out_channel = channel0 + 0u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_3_0));
        }
      }
      {
        let out_channel = channel0 + 16u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_3_1));
        }
      }
      {
        let out_channel = channel0 + 32u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_3_2));
        }
      }
      {
        let out_channel = channel0 + 48u;
        if (out_channel < CZ) {
          store_output(row, out_channel, vec2<f32>(acc_3_3));
        }
      }
    }
  }
}