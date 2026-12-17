// Validate both engines before aggregating GPU profiles. Shares use summed
// dispatch durations, which can overlap and differ from wall time.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const names = {
  triangle_norm: 'tri.normalize', 'tri.normalize-stats': 'tri.normalize',
  triangle_ab: 'tri.project', triangle_contract: 'tri.contract',
  triangle_contract_in: 'tri.contract', triangle_hidden: 'tri.normalize-hidden',
  triangle_project: 'tri.project-out', grid_norm: 'grid.normalize',
  grid_norm_t: 'grid.normalize', grid_bias: 'grid.bias', grid_project: 'grid.project',
  grid_attend: 'grid.attend', grid_attend_t: 'grid.attend',
  grid_out: 'grid.project-out', grid_out_t: 'grid.project-out',
  pair_transition: 'pair-transition', pair_logits: 'pair-logits',
  single_project: 'single.project', single_attend: 'single.attend',
  single_out: 'single.project-out', single_transition: 'single-transition',
  single_down: 'single-transition',
};
const stages = [...new Set(Object.values(names))].sort();
const sum = values => values.reduce((a, b) => a + b, 0);
const gcd = (a, b) => b ? gcd(b, a % b) : a;

export function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function checkDrift(drift) {
  for (const {rel, active} of [drift.pair, drift.single]) {
    assert(rel >= 0 && rel <= 1e-4 && active >= 0 && active <= 1e-4);
  }
}

export function checkedRun(folder, engine, n) {
  const raw = JSON.parse(readFileSync(join(folder, engine + '-' + n + '.json')));
  const {split, normal} = raw;
  assert.equal(raw.n, n);
  if (engine === 'rust') {
    assert.equal(raw.layers, 48);
    assert.equal(raw.dispatches, split.dispatches);
    checkDrift(raw.drift);
  } else {
    assert.equal(raw.taps, 0);
    assert(raw.features.includes('timestamp-query') && !raw.features.includes('shader-f16'));
  }
  assert.equal(split.dispatches, normal.dispatches);
  assert.equal(split.dispatches, split.order.length * 48);
  assert.equal(split.ns.length, 48);
  for (const {ns, order, sumMs, elapsed, spanMs} of [normal, split]) {
    assert(ns.every(row => row.length === order.length));
    assert(ns.flat().every(t => Number.isFinite(t) && t >= 0));
    assert(Math.abs(sum(ns.map(sum)) / 1e6 - sumMs) <= 1e-9 * sumMs);
    assert(elapsed > 0 && sumMs > 0 && spanMs > 0);
  }

  const labels = split.order.map(label => names[label] ?? label);
  assert.deepEqual([...new Set(labels)].sort(), stages);
  const layers = split.ns.map(row => {
    const groups = {};
    row.forEach((t, i) => { groups[labels[i]] = (groups[labels[i]] ?? 0) + t / 1e6; });
    return {groups, max: Math.max(...Object.values(groups)), ms: sum(row) / 1e6};
  });
  const groups = {};
  for (const name of Object.keys(layers[0].groups)) {
    const times = layers.map(layer => layer.groups[name]);
    const ms = sum(times);
    groups[name] = {
      ms, pct: 100 * ms / split.sumMs, layerMedianMs: median(times),
      layerMedianPct: median(times.map((t, i) => 100 * t / layers[i].ms)),
      wins: times.filter((t, i) => t === layers[i].max).length,
    };
  }
  Object.values(groups).sort((a, b) => b.ms - a.ms)
    .forEach((group, i) => { group.rank = i + 1; });
  const ns = split.ns.flat();
  return {
    n, dispatches: split.dispatches, normalPasses: normal.ns.flat().length,
    zeroDurations: ns.filter(t => t === 0).length, rawStepNs: ns.map(Math.round).reduce(gcd),
    controlMs: normal.spanMs, splitMs: split.spanMs, sumMs: split.sumMs,
    wallNormalMs: normal.elapsed, wallSplitMs: split.elapsed,
    spanChangePct: 100 * (split.spanMs / normal.spanMs - 1), groups,
  };
}

function aggregate(series, name) {
  const samples = series.map(run => run.groups[name]);
  const shares = samples.map(sample => sample.pct);
  return {
    pct: sum(shares) / shares.length, low: Math.min(...shares), high: Math.max(...shares),
    ranks: samples.map(s => s.rank), wins: sum(samples.map(s => s.wins)),
  };
}

export function summary(folders) {
  assert(folders.length);
  const rows = [512, 1024].map(n => {
    const runs = {};
    for (const engine of ['js', 'rust']) {
      runs[engine] = folders.map(folder => checkedRun(folder, engine, n));
    }
    const stats = stages.map(name => ({
      name, js: aggregate(runs.js, name), rust: aggregate(runs.rust, name),
    }));
    return {n, runs, stages: stats.sort((a, b) => b.rust.pct - a.rust.pct)};
  });
  return {
    rounds: folders.length, layers: 48, rows,
    statistic: 'Mean share of summed GPU pass times across runs. Directions merged. Passes may overlap. Control measures the full GPU span with the original grouping.',
    input: 'Seeded FP32 inputs, last three positions masked, same AF3 INT5 weights expanded to FP32.',
    validation: 'Timed outputs matched the untimed output from their own engine bit for bit. Rust vs JS relative L2 tested on full and unmasked final tensors.',
  };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  console.log(JSON.stringify(summary(process.argv.slice(2)), null, 2));
}
