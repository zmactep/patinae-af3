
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
const PAIRS: u32 = L * L;
// 🔴 THE PROJECTIONS' OWN, BECAUSE IT HAS TO BE FORCEABLE. Exceeding 65535 row
// tiles needs about 1450 residues, and the contraction is O(n^3) - no CPU
// reference can follow a differential at that size, so the z path could only
// ever be checked by folding a real 1500-mer and hoping. Lowering this instead
// puts group.z > 0 at 68 residues, where the reference is a few milliseconds.
const PROJECT_GRID_WIDTH: u32 = 32768u;
const W_LINEARAPWEIGHT: u32 = 256u;
const W_LINEARAPBIAS: u32 = 16640u;
const W_LINEARAGWEIGHT: u32 = 16768u;
const W_LINEARAGBIAS: u32 = 33152u;
const W_LINEARBPWEIGHT: u32 = 33280u;
const W_LINEARBPBIAS: u32 = 49664u;
const W_LINEARBGWEIGHT: u32 = 49792u;
const W_LINEARBGBIAS: u32 = 66176u;

fn logistic(value: f32) -> f32 {
  return 1.0 / (1.0 + exp(-value));
}

const TILE_ROWS: u32 = 64u;
const TILE_COLUMNS: u32 = 32u;

@group(0) @binding(0) var<storage, read> z: array<f32>;
@group(0) @binding(1) var<storage, read> mask: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> a: array<f32>;
@group(0) @binding(4) var<storage, read_write> b: array<f32>;



var<workgroup> tile_source: array<vec4<f32>, 272>;
// 🔴 ONE vec4 A CELL, NOT FOUR ARRAYS. a, b and their two gates are four
// separate matrices contracted over the same source, so the four weights a
// (k, channel) cell needs are always wanted together. Packed as a vec4 the
// inner loop reads them in ONE instruction and accumulates them in one
// multiply-add instead of four - the same arithmetic, a quarter of the issue
// slots. Priced before it was written: replacing these reads with a constant
// took the kernel from 0.525 ms to 0.375, so they were 29% of it.
var<workgroup> tile_weight: array<vec4<f32>, 512>;

@group(0) @binding(5) var<uniform> region: vec4<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
) {
  // Load channels along x, then exchange x and y through shared memory.
  // Adjacent lanes write adjacent pairs in the channel-major output.
  let start = (group.y + group.z * PROJECT_GRID_WIDTH) * TILE_ROWS;
  let row0 = start + local.y;
  let output_row = start + local.x;
  let h0 = region.w + group.x * TILE_COLUMNS;
  let tile_index = local.y * 17u + local.x;
  let full_rows = row0 + 48u < region.y;
  let s_base0 = row0 * CZ_STRIDE + local.x;

  // Each cell accumulates (a, a's gate, b, b's gate).
  let h_0 = h0 + local.y + 0u;
  let stage_col_0 = local.y + 0u;
  let stage_h_0 = h0 + stage_col_0;
  let w_slot_0 = local.x * TILE_COLUMNS + stage_col_0;
  let w_base_0 = stage_h_0 * CZ + local.x;
  let bias_0 = vec4<f32>(
      weights[W_LINEARAPBIAS + h_0],
      weights[W_LINEARAGBIAS + h_0],
      weights[W_LINEARBPBIAS + h_0],
      weights[W_LINEARBGBIAS + h_0]);
  var acc_0_0 = bias_0;
  var acc_1_0 = bias_0;
  var acc_2_0 = bias_0;
  var acc_3_0 = bias_0;
  let h_1 = h0 + local.y + 16u;
  let stage_col_1 = local.y + 16u;
  let stage_h_1 = h0 + stage_col_1;
  let w_slot_1 = local.x * TILE_COLUMNS + stage_col_1;
  let w_base_1 = stage_h_1 * CZ + local.x;
  let bias_1 = vec4<f32>(
      weights[W_LINEARAPBIAS + h_1],
      weights[W_LINEARAGBIAS + h_1],
      weights[W_LINEARBPBIAS + h_1],
      weights[W_LINEARBGBIAS + h_1]);
  var acc_0_1 = bias_1;
  var acc_1_1 = bias_1;
  var acc_2_1 = bias_1;
  var acc_3_1 = bias_1;
  for (var c0 = 0u; c0 < CZ; c0 += 16u) {
    let source_c = c0 + local.x;

    var staged = vec4<f32>(0.0);
    if (full_rows) {
        let s0 = s_base0 + c0;
        staged.x = z[s0 + 0u * CZ_STRIDE];
      staged.y = z[s0 + 16u * CZ_STRIDE];
      staged.z = z[s0 + 32u * CZ_STRIDE];
      staged.w = z[s0 + 48u * CZ_STRIDE];
      } else {
        {
          let row = row0 + 0u;
          if (row < region.y) { staged.x = z[row * CZ_STRIDE + source_c]; }
        }
      {
          let row = row0 + 16u;
          if (row < region.y) { staged.y = z[row * CZ_STRIDE + source_c]; }
        }
      {
          let row = row0 + 32u;
          if (row < region.y) { staged.z = z[row * CZ_STRIDE + source_c]; }
        }
      {
          let row = row0 + 48u;
          if (row < region.y) { staged.w = z[row * CZ_STRIDE + source_c]; }
        }
      }
    tile_source[tile_index] = staged;
    {
      let weight_index = w_base_0 + c0;
      tile_weight[w_slot_0] = vec4<f32>(
        weights[W_LINEARAPWEIGHT + weight_index],
        weights[W_LINEARAGWEIGHT + weight_index],
        weights[W_LINEARBPWEIGHT + weight_index],
        weights[W_LINEARBGWEIGHT + weight_index]);
    }
    {
      let weight_index = w_base_1 + c0;
      tile_weight[w_slot_1] = vec4<f32>(
        weights[W_LINEARAPWEIGHT + weight_index],
        weights[W_LINEARAGWEIGHT + weight_index],
        weights[W_LINEARBPWEIGHT + weight_index],
        weights[W_LINEARBGWEIGHT + weight_index]);
    }
    workgroupBarrier();
    {
      let x = tile_source[local.x * 17u + 0u];
      {
        let packed = tile_weight[0u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[16u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 1u];
      {
        let packed = tile_weight[32u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[48u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 2u];
      {
        let packed = tile_weight[64u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[80u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 3u];
      {
        let packed = tile_weight[96u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[112u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 4u];
      {
        let packed = tile_weight[128u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[144u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 5u];
      {
        let packed = tile_weight[160u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[176u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 6u];
      {
        let packed = tile_weight[192u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[208u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 7u];
      {
        let packed = tile_weight[224u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[240u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 8u];
      {
        let packed = tile_weight[256u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[272u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 9u];
      {
        let packed = tile_weight[288u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[304u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 10u];
      {
        let packed = tile_weight[320u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[336u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 11u];
      {
        let packed = tile_weight[352u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[368u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 12u];
      {
        let packed = tile_weight[384u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[400u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 13u];
      {
        let packed = tile_weight[416u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[432u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 14u];
      {
        let packed = tile_weight[448u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[464u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    {
      let x = tile_source[local.x * 17u + 15u];
      {
        let packed = tile_weight[480u + local.y];
        acc_0_0 += x.x * packed;
      acc_1_0 += x.y * packed;
      acc_2_0 += x.z * packed;
      acc_3_0 += x.w * packed;
      }
      {
        let packed = tile_weight[496u + local.y];
        acc_0_1 += x.x * packed;
      acc_1_1 += x.y * packed;
      acc_2_1 += x.z * packed;
      acc_3_1 += x.w * packed;
      }
    }
    workgroupBarrier();
  }
  {
    let row = output_row + 0u;
    if (row < region.y) {
      let pair_mask = mask[region.z + row];
      {
        let h = h0 + local.y + 0u;
        if (h < CH) {
          let cell = vec4<f32>(acc_0_0);
          let index = (h - region.w) * PAIRS + region.z + row;
          a[index] = pair_mask * cell.x * logistic(cell.y);
          b[index] = pair_mask * cell.z * logistic(cell.w);
        }
      }
      {
        let h = h0 + local.y + 16u;
        if (h < CH) {
          let cell = vec4<f32>(acc_0_1);
          let index = (h - region.w) * PAIRS + region.z + row;
          a[index] = pair_mask * cell.x * logistic(cell.y);
          b[index] = pair_mask * cell.z * logistic(cell.w);
        }
      }
    }
  }
  {
    let row = output_row + 16u;
    if (row < region.y) {
      let pair_mask = mask[region.z + row];
      {
        let h = h0 + local.y + 0u;
        if (h < CH) {
          let cell = vec4<f32>(acc_1_0);
          let index = (h - region.w) * PAIRS + region.z + row;
          a[index] = pair_mask * cell.x * logistic(cell.y);
          b[index] = pair_mask * cell.z * logistic(cell.w);
        }
      }
      {
        let h = h0 + local.y + 16u;
        if (h < CH) {
          let cell = vec4<f32>(acc_1_1);
          let index = (h - region.w) * PAIRS + region.z + row;
          a[index] = pair_mask * cell.x * logistic(cell.y);
          b[index] = pair_mask * cell.z * logistic(cell.w);
        }
      }
    }
  }
  {
    let row = output_row + 32u;
    if (row < region.y) {
      let pair_mask = mask[region.z + row];
      {
        let h = h0 + local.y + 0u;
        if (h < CH) {
          let cell = vec4<f32>(acc_2_0);
          let index = (h - region.w) * PAIRS + region.z + row;
          a[index] = pair_mask * cell.x * logistic(cell.y);
          b[index] = pair_mask * cell.z * logistic(cell.w);
        }
      }
      {
        let h = h0 + local.y + 16u;
        if (h < CH) {
          let cell = vec4<f32>(acc_2_1);
          let index = (h - region.w) * PAIRS + region.z + row;
          a[index] = pair_mask * cell.x * logistic(cell.y);
          b[index] = pair_mask * cell.z * logistic(cell.w);
        }
      }
    }
  }
  {
    let row = output_row + 48u;
    if (row < region.y) {
      let pair_mask = mask[region.z + row];
      {
        let h = h0 + local.y + 0u;
        if (h < CH) {
          let cell = vec4<f32>(acc_3_0);
          let index = (h - region.w) * PAIRS + region.z + row;
          a[index] = pair_mask * cell.x * logistic(cell.y);
          b[index] = pair_mask * cell.z * logistic(cell.w);
        }
      }
      {
        let h = h0 + local.y + 16u;
        if (h < CH) {
          let cell = vec4<f32>(acc_3_1);
          let index = (h - region.w) * PAIRS + region.z + row;
          a[index] = pair_mask * cell.x * logistic(cell.y);
          b[index] = pair_mask * cell.z * logistic(cell.w);
        }
      }
    }
  }
}