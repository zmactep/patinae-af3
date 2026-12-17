// Optional WebGPU comparison, invoked by cargo xtask compare in a private directory.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { closeSync, mkdirSync, openSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { paired } from './paired.mjs';
import { checkedRun, checkDrift, summary } from './profile_report.mjs';

const reference = fileURLToPath(new URL('./reference.mjs', import.meta.url));
const save = (path, data) => writeFileSync(path, JSON.stringify(data, null, 2) + '\n');

function install(data) {
  const repo = join(data, 'colabfold-js');
  const url = 'https://github.com/sokrypton/colabfold-js.git';
  const revision = '259d63412ba05a6ddfefa49a6a05c22bd8130902';
  const git = (...args) => execFileSync('git', ['-C', repo, ...args], {stdio: 'inherit'});
  mkdirSync(repo);
  git('init', '-q');
  git('fetch', '-q', '--depth=1', url, revision);
  git('checkout', revision, '--', 'webgpu', 'cpu', 'shared', 'package.json', 'LICENSE');
  execFileSync('npm', ['install', '--prefix', '.', '--ignore-scripts', '--no-audit', '--no-fund', 'webgpu@0.4.0'],
    {cwd: data, stdio: 'inherit', shell: process.platform === 'win32'});
}

function command(data, engine, n, mode) {
  const env = {...process.env};
  delete env.AF3_PAIRED_ROUNDS;
  if (engine === 'js') {
    return {cmd: process.execPath, args: [reference, data, String(n), mode], env};
  }
  const [cmd, args] = JSON.parse(env.AF3_HARNESS);
  env.AF3_BENCH_ARGS = JSON.stringify([mode, join(data, 'weights'), String(n), join(data, String(n))]);
  return {cmd, args, env};
}

function run(data, folder, engine, n, mode) {
  console.log(mode, engine, n);
  const {cmd, args, env} = command(data, engine, n, mode);
  const log = join(folder, engine + '-' + n + '.log');
  const fd = openSync(log, 'w');
  try {
    const stdout = execFileSync(cmd, args, {
      env, encoding: 'utf8', stdio: ['ignore', 'pipe', fd], maxBuffer: 16 * 1024 * 1024,
    });
    const results = stdout.split(/\r?\n/).filter(line => line.startsWith('{'));
    assert.equal(results.length, 1, log);
    return JSON.parse(results[0]);
  } finally {
    closeSync(fd);
  }
}

function profile(data) {
  const first = join(data, 'data');
  const repeat = join(data, 'repeat');
  function record(folder, engines, lengths) {
    mkdirSync(folder);
    for (const engine of engines) {
      for (const n of lengths) {
        save(join(folder, engine + '-' + n + '.json'), run(data, folder, engine, n, 'profile'));
        checkedRun(folder, engine, n);
      }
    }
  }
  record(first, ['js', 'rust'], [32, 512, 1024]);
  record(repeat, ['rust', 'js'], [1024, 512]);
  save(join(data, 'profile.json'), summary([first, repeat]));
}

export async function compare(data, lengths, timed) {
  const folder = join(data, 'trace');
  mkdirSync(folder);
  const traces = new Map();
  for (const n of lengths) {
    const reference = run(data, folder, 'js', n, 'export');
    assert.equal(reference.taps, 48);
    const result = run(data, folder, 'rust', n, 'check');
    save(join(folder, n + '.json'), result);
    assert.equal(result.trace.length, 48);
    result.trace.forEach(({layer, ...refs}, i) => {
      assert.equal(layer, i + 1);
      assert(refs.gpu);
      Object.values(refs).forEach(checkDrift);
    });
    traces.set(n, result);
  }

  const root = join(data, 'paired');
  mkdirSync(root);
  const rows = [];
  for (const n of timed) {
    const output = join(root, String(n));
    mkdirSync(output);
    const row = await paired(output, n, {
      rust: command(data, 'rust', n, 'bench'), js: command(data, 'js', n, 'bench'),
    }, traces.get(n));
    console.log(row);
    rows.push(row);
    save(join(root, 'results.json'), rows);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [data, mode] = process.argv.slice(2);
  install(data);
  if (mode === 'profile') profile(data);
  else await compare(data, [32, 35, 256, 257, 512, 513, 1024], [512, 1024]);
}
