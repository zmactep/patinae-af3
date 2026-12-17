
const N: u32 = __TOKENS__u;
@group(0) @binding(0) var<storage,read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> w: array<f32>;
@group(0) @binding(2) var<storage,read_write> single: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){
  let col=g.y*64u+lane;
  var acc=vec4<f32>(0.);
  for (var i = 0u; i < 1536u; i += 8u) {
    acc+=x[g.x*1536u+(i + 0u)]*w[1180416u+(i + 0u)*384u+col];

    acc+=x[g.x*1536u+(i + 1u)]*w[1180416u+(i + 1u)*384u+col];

    acc+=x[g.x*1536u+(i + 2u)]*w[1180416u+(i + 2u)*384u+col];

    acc+=x[g.x*1536u+(i + 3u)]*w[1180416u+(i + 3u)*384u+col];

    acc+=x[g.x*1536u+(i + 4u)]*w[1180416u+(i + 4u)*384u+col];

    acc+=x[g.x*1536u+(i + 5u)]*w[1180416u+(i + 5u)*384u+col];

    acc+=x[g.x*1536u+(i + 6u)]*w[1180416u+(i + 6u)*384u+col];

    acc+=x[g.x*1536u+(i + 7u)]*w[1180416u+(i + 7u)*384u+col];

  }
  let row=g.x*4u;
  let base=row*384u+col;
  single[base]+=acc.x;
  if(row+1u<N){single[base+384u]+=acc.y;}
  if(row+2u<N){single[base+768u]+=acc.z;}
  if(row+3u<N){single[base+1152u]+=acc.w;}
}
