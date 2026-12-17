// Reference implementation 259d6341 for numerical checks and timing only.
import { existsSync, readFileSync, writeFileSync, mkdirSync, readSync, writeSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import assert from 'node:assert/strict';

const [root, length, mode = 'export'] = process.argv.slice(2);
const n = Number(length);
const profile = mode === 'profile';
assert(['cpu', 'export', 'bench', 'profile'].includes(mode));
assert(Number.isInteger(n) && n > 3 && n <= 1024);
const js = name => import(pathToFileURL(join(resolve(root), 'colabfold-js', name)));
const { openAf3Store, pairformerBlockWeights, af3Dialect } = await js('shared/af3/weights/weights.js');
const { pairformerBlock } = await js('cpu/af3/trunk/pairformer.js');
const { Af3PairformerStackGpu } = await js('webgpu/af3/trunk/pairformer-block.js');
const { requestAlphaFoldDevice } = await js('webgpu/runtime/device.js');
const { memorySnapshot } = await js('webgpu/runtime/device-memory.js');
const { create, globals } = await js('../node_modules/webgpu/index.js');
Object.assign(globalThis, globals);
const out = join(root, String(n));
mkdirSync(out, { recursive: true, mode: 0o700 });
const save = (name, data) => writeFileSync(join(out, name), data);
const weights = resolve(root, 'weights');
globalThis.fetch = async url => {
  const name = fileURLToPath(url.url ?? url);
  assert(name.startsWith(weights + sep));
  const bytes = readFileSync(name);
  return new Response(bytes, { headers: { 'content-length': String(bytes.length) } });
};
const loadStart = performance.now();
const store = await openAf3Store(pathToFileURL(join(weights, 'manifest.json')).href);
const dialect = af3Dialect(store);
const blocks = [];
for(let i=0;i<48;i++) blocks.push(await pairformerBlockWeights(store, i));
const block = blocks[0];
const loadedMs = performance.now()-loadStart;
assert.equal(block.pairChannels, 128);
assert.equal(block.singleChannels, 384);

// Same seeded input and padded tail as tools/native-ref/af3/export-block.mjs.
let seed = n === 35 ? 54671 : 12345;
const rand = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
const normal = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
const pair = new Float32Array(n*n*128);
for(let i=0;i<pair.length;++i) pair[i]=normal();
const single = Float32Array.from({ length: n*384 }, normal);
const seqMask = Float32Array.from({ length:n }, (_, i) => Number(i < n-3));
const pairMask = Float32Array.from({ length:n*n }, (_, i) => seqMask[Math.floor(i/n)] * seqMask[i%n]);
// Exercise the transposed mask with an asymmetric fixture.
if (n === 35) {
  for (let i=0; i<pairMask.length; ++i) if (i%13===1 || i%n<=1) pairMask[i]=0;
}
const state = { pair, single, seqMask, pairMask, tokens:n };
const keys = ['pair','single'];
const bytes = a => Buffer.from(a.buffer,a.byteOffset,a.byteLength);
if (mode === 'export' || (profile && !existsSync(join(out,'pair.f32')))) {
  for(const key of [...keys,'seqMask','pairMask']) save(key+'.f32',state[key]);
} else {
  for(const key of [...keys,'seqMask','pairMask']) assert(readFileSync(join(out,key+'.f32')).equals(bytes(state[key])));
}
if(mode==='cpu'){
  let current=state;
  for(let i=0;i<48;i++){
    current={...state,...pairformerBlock(current,blocks[i],dialect)};
    for(const key of keys){
      assert(current[key].every(Number.isFinite));
      save('cpu-'+(i+1)+'.'+key,current[key]);
    }
  }
  console.log(n,'CPU reference complete');
  process.exit(0);
}
const start=performance.now();
// Keep the Node Dawn instance alive while native callbacks can still run.
// The last use of the local gpu binding would otherwise be requestAdapter.
const instanceKey = Symbol('Dawn owner');
const gpu = globalThis[instanceKey] = create([]);
const adapter = await gpu.requestAdapter({powerPreference:'high-performance'});
assert(adapter);
const device = await requestAlphaFoldDevice(adapter,{withholdFeatures:[...adapter.features].filter(f=>!profile || f!=='timestamp-query'),measureOccupancy:false});
if (profile) assert(device.features.has('timestamp-query'), 'GPU timestamps unavailable');
assert(!device.features.has('shader-f16'));
device.addEventListener('uncapturederror',e=>{throw e.error;});
console.error(JSON.stringify({adapter:adapter.info.description, storage:device.limits.maxStorageBufferBindingSize, buffer:device.limits.maxBufferSize}));
const stack = new Af3PairformerStackGpu(device,{residentWeights:true,weightPrecision:'f32',pairWeightPrecision:'f32',accumulatePrecision:'f32',stagedPrecision:'f32'});
// Only the oracle pass has taps. The benchmark runs the original stack unchanged.
const options={};
let taps=0;
if(mode==='export'){
  const sources={}, dest={};
  const make=device.createBuffer.bind(device);
  device.createBuffer = desc=>{
    const b=make(desc);
    for(const k of keys)if(desc.label==='af3-block.'+k){
      sources[k]=b;
      dest[k]=make({size:b.size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    }
    return b;
  };
  options.onBlock=async i=>{
    assert.equal(i,taps++);
    const encoder=device.createCommandEncoder();
    for(const k of keys)encoder.copyBufferToBuffer(sources[k],0,dest[k],0,sources[k].size);
    device.queue.submit([encoder.finish()]);
    for(const k of keys){
      await dest[k].mapAsync(GPUMapMode.READ);
      const vals=new Float32Array(dest[k].getMappedRange());
      for (let t=0;t<vals.length;t++) if (!Number.isFinite(vals[t])) throw Error("non-finite reference");
      save('gpu-'+(i+1)+'.'+k,vals);
      dest[k].unmap();
    }
  };
}
const run=()=>stack.run(state,blocks,dialect,options);
const initial=await run();
const firstMs=performance.now()-start+loadedMs;
assert(stack.residentWeights && !stack.degradedTo);
if(mode==='export')assert.equal(taps,48);
const timings={};
if (profile) {
  const {measure} = await import('./timestamps.mjs');
  const tuning = await js('webgpu/runtime/device-profile.js');
  for(const k of keys) {
    for(let i=0;i<initial[k].length;i++) if (!Number.isFinite(initial[k][i])) throw Error('non-finite reference');
  }
  const validate = result => {
    for(const k of keys) assert(bytes(result[k]).equals(bytes(initial[k])), k+' changed during profiling');
    assert(stack.residentWeights && !stack.degradedTo);
  };
  for (const k of keys) {
    const file='gpu-48.'+k;
    if (!existsSync(join(out,file))) save(file,initial[k]);
  }
  for (const pass of ['normal','split']) {
    timings[pass]=await measure(device,run,tuning,pass==='split',validate);
    console.error(pass,timings[pass].sumMs,timings[pass].spanMs,timings[pass].elapsed,timings[pass].order.length);
  }
  assert.equal(timings.normal.dispatches,timings.split.dispatches);
}
for(const k of keys) assert(readFileSync(join(out,'gpu-48.'+k)).equals(bytes(initial[k])));
const times=[];
if(mode==='bench'){
  const rounds=Number(process.env.AF3_PAIRED_ROUNDS ?? 0);
  for(let j=rounds?0:-2;j<(rounds||8);j++){
    if(rounds){
      writeSync(1,'ready\n');
      assert.equal(readSync(0,Buffer.alloc(1),0,1,null),1);
    }
    const t=performance.now();
    const res=await run();
    const ms=performance.now()-t;
    for(const k of keys)assert(bytes(res[k]).equals(bytes(initial[k])));
    if(j>=0)times.push(ms);
  }
}
const memory=memorySnapshot(device);
console.log(JSON.stringify({n,...timings,adapter:adapter.info.description,features:[...device.features],firstMs,loadedMs,times,peak:memory.peakBytes,peakByLabel:memory.peakByLabel,held:memory.residentBytes,taps}));
await device.queue.onSubmittedWorkDone();
device.destroy();
await new Promise(resolve => setImmediate(resolve));
delete globalThis[instanceKey];
