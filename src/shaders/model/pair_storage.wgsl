// Both slabs end on Pairformer page boundaries. The remaining kernels
// address the same FP32 values by their global channel index.
const PAIR_SPLIT = __PAIR_SPLIT__u;
@group(0) @binding(0) var<storage, read_write> pair_lo: array<f32>;
@group(0) @binding(1) var<storage, read_write> pair_hi: array<f32>;

fn load_pair(at: u32) -> f32 {
  if (at < PAIR_SPLIT) { return pair_lo[at]; }
  return pair_hi[at - PAIR_SPLIT];
}

fn store_pair(at: u32, value: f32) {
  if (at < PAIR_SPLIT) { pair_lo[at] = value; }
  else { pair_hi[at - PAIR_SPLIT] = value; }
}
