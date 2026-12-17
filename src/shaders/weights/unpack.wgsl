
// 🔴 FOUR SOURCES A DESTINATION, BECAUSE A PACKED WEIGHT IS NOT ALWAYS A COPY.
// The contiguous case is "parts = 1": destination element d reads source
// element "bias0 + d". The reshapes this repository's packers do are all the
// same shape of thing one step out - destination element d reads
//
//     part = d % parts
//     d2   = d / parts
//     src  = bias[part] + (d2 / inner) * outerStride + (d2 % inner) * innerStride
//
// which covers a transpose (parts 1, inner = rows, innerStride = columns,
// outerStride = 1), AF3's interleaved a/b split (inner = C, innerStride = 2C,
// outerStride = 2, bias 0 or 1) and the matrix path's four-role interleave
// (parts 4, one bias a role). The DESTINATION stays contiguous, which is what
// keeps one invocation owning one whole word and lets this be a plain store
// rather than an atomic read-modify-write of sixteen bits.
struct Params {
  codeBase: vec4<u32>,      // in bytes, into the code buffer, one a part
  scaleBase: vec4<u32>,     // in f16 elements, into the scale table
  bias: vec4<u32>,          // the source element each part counts from
  groupBase: vec4<u32>,     // the group scaleBase corresponds to
  count: u32,
  destWord: u32,            // first destination word
  parts: u32,
  inner: u32,
  innerStride: u32,
  outerStride: u32,
  destStride: u32,
  partRun: u32,          // how many destination elements a part owns in a row
  // [0].x is the tensor's first workgroup; row 0's [0].y is the total.
  padding: array<vec4<u32>, 10>,
};

@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<u32>;
@group(0) @binding(2) var<storage, read> zeros: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read> table: array<Params>;

// 🔴 SELECTED, NOT SUBSCRIPTED: unpack2x16float(w)[index & 1u] is a dynamic
// vector index, which CLAUDE.md prices at 4x in a hot loop.
fn scale_at(index: u32) -> f32 {
  let pair = unpack2x16float(scales[index >> 1u]);
  return select(pair.x, pair.y, (index & 1u) == 1u);
}
fn zero_at(index: u32) -> f32 {
  let pair = unpack2x16float(zeros[index >> 1u]);
  return select(pair.x, pair.y, (index & 1u) == 1u);
}

/** One element of this destination run, counted from its first. */
fn decode_at(p: Params, absolute: u32, codeBase: u32, scaleBase: u32, groupBase: u32) -> f32 {
  let group = absolute / GROUP;
  let table = scaleBase + (group - groupBase);
  let scale = scale_at(table);
  let zero = zero_at(table);
  let bit = (absolute % GROUP) * 5u;
  // The code's first bit in the whole code buffer, read as one word or two:
  // a code is at most eight bits wide, so it crosses at most one word boundary.
  let start = (codeBase + (group - groupBase) * GROUP_BYTES) * 8u + bit;
  let word = start >> 5u;
  let shift = start & 31u;
  var bits = codes[word] >> shift;
  if (shift > 27u) { bits = bits | (codes[word + 1u] << (32u - shift)); }
  let code = bits & 31u;
  return f32(code) * scale + zero;
}

fn value_at(p: Params, within: u32) -> f32 {
  // 🔴 SELECTED, NOT SUBSCRIPTED. "p.codeBase[part]" is a dynamic index
  // into a vector, which WGSL puts in addressable memory - see CLAUDE.md, where
  // that costs 4x in a hot loop. Four parts is three selects.
  // 🔴 A PART OWNS A RUN, NOT AN ELEMENT. With partRun 1 the parts alternate
  // element by element, which is the four-role interleave; with partRun equal
  // to a matrix's column count they alternate in whole rows, which is two
  // matrices concatenated along their COLUMNS. ESMFold2's adaptive LayerNorm
  // wants the second: its gate and its shift are one buffer so the kernel reads
  // them in one dispatch, and building that on the host is 54 MiB of copy and
  // narrowing a fold.
  let part = select(0u, (within / p.partRun) % p.parts, p.parts > 1u);
  var codeBase = p.codeBase.x;
  var scaleBase = p.scaleBase.x;
  var bias = p.bias.x;
  var groupBase = p.groupBase.x;
  if (part == 1u) {
    codeBase = p.codeBase.y; scaleBase = p.scaleBase.y;
    bias = p.bias.y; groupBase = p.groupBase.y;
  } else if (part == 2u) {
    codeBase = p.codeBase.z; scaleBase = p.scaleBase.z;
    bias = p.bias.z; groupBase = p.groupBase.z;
  } else if (part == 3u) {
    codeBase = p.codeBase.w; scaleBase = p.scaleBase.w;
    bias = p.bias.w; groupBase = p.groupBase.w;
  }
  let d2 = (within / (p.partRun * p.parts)) * p.partRun
    + (within % p.partRun);
  let absolute = bias + (d2 / p.inner) * p.outerStride
    + (d2 % p.inner) * p.innerStride;
  return decode_at(p, absolute, codeBase, scaleBase, groupBase);
}

const GROUP: u32 = 32u;
const GROUP_BYTES: u32 = 20u;

// 🔴 EVERY TENSOR OF A PLAN IN ONE DISPATCH. One dispatch a tensor put a
// barrier between each - they all write the destination - and a streamed fold
// replays twelve thousand tensors: int5-replay was 132 ms of GPU a fold, and is
// 88. Each workgroup owns REPLAY_RUN consecutive slots of one tensor and finds
// which by a binary search over the tensors' first workgroups, once.
const REPLAY_RUN: u32 = 512u;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let wg = group.x + group.y * 65535u;
  if (wg >= table[0].padding[0].y) { return; }
  var low = 0u;
  var high = arrayLength(&table) - 1u;
  while (low < high) {
    let middle = (low + high + 1u) / 2u;
    if (table[middle].padding[0].x <= wg) { low = middle; } else { high = middle - 1u; }
  }
  let params = table[low];
  let slots = params.count;
  let first = (wg - params.padding[0].x) * REPLAY_RUN;
  for (var k = 0u; k < REPLAY_RUN; k += 64u) {
    let slot = first + k + lid.x;
    if (slot < slots) { element(params, slot); }
  }
}

fn element(params: Params, slot: u32) {
  // 🔴 ONE ELEMENT A WORD, SO THE DESTINATION MAY STRIDE. An f32 element IS a
  // word, so writing every fourth one races nobody - which is what lets grid
  // attention's four interleaved projections be four dispatches instead of one
  // mapping they cannot share. The f16 path below cannot do this: two elements
  // share a word and a strided write would be a read-modify-write of sixteen
  // bits, which WGSL has no way to do.
  let within = slot;
  if (within >= params.count) { return; }
  let at = params.destWord + params.destStride * within;
  // Zero parts denotes a literal FP32 run interleaved with INT5 tensors.
  if (params.parts == 0u) {
    output[at] = codes[params.codeBase.x / 4u + within];
  } else {
    output[at] = bitcast<u32>(value_at(params, within));
  }
}