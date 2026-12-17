// Wait for one worker to finish validation before giving the GPU to the other.
// The handshake is outside both timers. Both processes keep their weights resident.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { closeSync, openSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { median } from './profile_report.mjs';

const rounds = 4;
const measureMemory = process.platform === 'darwin';

function start(folder, key, {cmd, args, env}) {
  const log = join(folder, key + '.log');
  const fd = openSync(log, 'w');
  const [file, ...argv] = measureMemory ? ['/usr/bin/time', '-l', cmd, ...args] : [cmd, ...args];
  let child;
  try {
    child = spawn(file, argv, {
      env: {...env, AF3_PAIRED_ROUNDS: String(rounds)}, stdio: ['pipe', 'pipe', fd],
    });
  } finally {
    closeSync(fd);
  }
  const done = once(child, 'close').catch(error => [error]);
  const lines = createInterface({input: child.stdout})[Symbol.asyncIterator]();
  async function next() {
    // The Rust test harness emits a header before the first handshake.
    for (;;) {
      const {value, done: ended} = await lines.next();
      if (ended) throw new Error(key + ' exited early (' + (await done)[0] + '), see ' + log);
      if (value && value !== 'running 1 test') return value;
    }
  }
  return {key, log, child, next, done};
}

async function collect(folder, commands) {
  const workers = [];
  const runs = {};
  try {
    for (const [key, command] of Object.entries(commands)) {
      const worker = start(folder, key, command);
      workers.push(worker);
      assert.equal(await worker.next(), 'ready');
    }
    for (let i = 0; i < rounds; i++) {
      for (const worker of i % 2 ? [...workers].reverse() : workers) {
        const {key, log, child, next, done} = worker;
        child.stdin.write('\n');
        const line = await next();
        if (i < rounds - 1) {
          assert.equal(line, 'ready');
          continue;
        }
        const result = JSON.parse(line);
        assert.equal((await done)[0], 0, log);
        if (measureMemory) {
          const report = readFileSync(log, 'utf8');
          result.footprint = Number(report.match(/(\d+)\s+peak memory footprint/)[1]);
          result.rss = Number(report.match(/(\d+)\s+maximum resident set size/)[1]);
        }
        runs[key] = result;
        writeFileSync(join(folder, key + '.json'), JSON.stringify(result) + '\n');
      }
    }
    return runs;
  } finally {
    for (const {child} of workers) child.stdin.end();
    await Promise.all(workers.map(worker => worker.done));
  }
}

export async function paired(folder, n, commands, trace) {
  const runs = await collect(folder, commands);
  const {rust, js} = runs;
  assert(js.taps === 0 && !js.features.includes('shader-f16'));
  assert(rust.layers === 48 && rust.weights === js.held);
  assert.deepEqual(rust.drift, trace.trace.at(-1).gpu);
  assert(rust.buffers === trace.buffers && rust.dispatches === trace.dispatches);
  const row = {n, samples: rounds};
  for (const [key, run] of Object.entries(runs)) {
    const {times} = run;
    assert.equal(run.n, n);
    assert.equal(times.length, rounds);
    assert(times.every(t => Number.isFinite(t) && t > 0));
    row[key] = {
      p50: median(times), min: Math.min(...times), max: Math.max(...times),
      buffersMiB: (key === 'js' ? run.peak : run.buffers) / 2**20,
    };
    if (measureMemory) row[key].footprintMiB = run.footprint / 2**20;
  }
  row.speedup = row.js.p50 / row.rust.p50;
  row.wins = rust.times.filter((t, i) => t < js.times[i]).length;
  return row;
}
