// Profile the pinned reference implementation without editing its sources.
// The pairformer runner has its own switch to emit a labelled pass per dispatch.
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';

export async function measure(device, run, tuning, split, validate) {
  const capacity = 4096;
  const sets = [];
  const labels = [];
  let dispatches=0;
  const factory = device.createCommandEncoder;
  const old = tuning.deviceTuning(device).batchComputePasses;
  if (split) tuning.setDeviceTuning(device, {batchComputePasses: false});
  device.createCommandEncoder = function(desc) {
    const encoder = factory.call(this, desc);
    if (desc?.label !== 'af3-pairformer-block') return encoder;
    const begin = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = pass => {
      const index = (labels.length * 2) % capacity;
      if (!index) sets.push(device.createQuerySet({type:'timestamp', count:capacity}));
      labels.push(pass.label);
      const recorded=begin({...pass, timestampWrites: {
        querySet:sets.at(-1), beginningOfPassWriteIndex:index, endOfPassWriteIndex:index+1,
      }});
      const dispatch=recorded.dispatchWorkgroups.bind(recorded);
      recorded.dispatchWorkgroups=(...args)=>{dispatches++; return dispatch(...args);};
      return recorded;
    };
    return encoder;
  };
  let elapsed;
  try {
    const start = performance.now();
    const res = await run();
    elapsed = performance.now()-start;
    validate(res);
  } finally {
    device.createCommandEncoder = factory;
    if (split) tuning.setDeviceTuning(device, {batchComputePasses:old});
  }
  // The reference queue pacer may split each layer differently.
  // Only the explicit one-pass-per-dispatch schedule repeats by layer.
  const rows = split ? 48 : 1;
  assert(labels.length >= 48 && labels.length%rows === 0, 'incomplete stack profile');
  assert(!split || dispatches===labels.length);
  const count = labels.length/rows;
  const order = labels.slice(0,count);
  for (let layer=1;layer<rows;layer++) {
    assert.deepEqual(labels.slice(layer*count,(layer+1)*count),order);
  }
  const size=labels.length*16;
  const result=device.createBuffer({size, usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
  const read=device.createBuffer({size, usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const encoder=device.createCommandEncoder();
  for (let i=0;i<sets.length;i++) {
    const offset=i*capacity;
    encoder.resolveQuerySet(sets[i],0,Math.min(capacity,2*labels.length-offset),result,offset*8);
  }
  encoder.copyBufferToBuffer(result,0,read,0,size);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const ts=new BigUint64Array(read.getMappedRange());
  const ns=Array.from({length:rows},(_,layer)=>order.map((_,op)=>{
    const i=2*(count*layer+op);
    assert(ts[i+1]>=ts[i] && ts[i]!==0n, 'invalid pass timestamp');
    return Number(ts[i+1]-ts[i]);
  }));
  const spanMs=Number(ts.at(-1)-ts[0])/1e6;
  const sumMs=ns.flat().reduce((s,t)=>s+t,0)/1e6;
  assert(sumMs>0 && spanMs>0);
  read.unmap();
  read.destroy();
  result.destroy();
  for(const set of sets) set.destroy();
  return {order, dispatches, ns, spanMs, sumMs, elapsed};
}
