import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { openDatabase, closeDatabase } from '../src/db.js';
import { Ledger } from '../src/ledger.js';
import { defaultConfig } from '../src/config.js';
import {
  TrainerRunner, buildJob, parseTrainerLine, parseTrainerResult, jobPaths,
} from '../src/trainer.js';

function makeEnv() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-trainer-'));
  const stateDir = path.join(dir, 'state');
  const repoDir = path.join(dir, 'repo');
  fs.mkdirSync(path.join(repoDir, 'trainer'), { recursive: true });
  fs.mkdirSync(stateDir, { recursive: true });
  const config = defaultConfig();
  config.stateDir = stateDir;
  config.repoDir = repoDir;
  config.genericPrompts = ['generic prompt 1'];
  const db = openDatabase(path.join(stateDir, 'moemem.db'));
  const ledger = new Ledger(db);
  return {
    dir, stateDir, repoDir, config, ledger,
    cleanup() {
      closeDatabase(db);
      fs.rmSync(dir, { recursive: true, force: true });
    },
  };
}

function makeFakeTrainer(env, mode = 'success') {
  const file = path.join(env.dir, `fake-trainer-${mode}`);
  const script = `#!/usr/bin/env node
const fs = require('node:fs');
const path = require('node:path');
const args = process.argv.slice(2);
const jobPath = args[args.indexOf('--job') + 1];
const job = JSON.parse(fs.readFileSync(jobPath, 'utf8'));
const dir = path.dirname(jobPath);
const resultPath = path.join(dir, job.job_id + '.result.json');
const emit = (obj) => process.stdout.write(JSON.stringify(obj) + '\\n');
emit({ type: 'progress', phase: 'digest', progress: 0.25, message: 'merging' });
emit({ type: 'progress', phase: 'train', progress: 0.75, message: 'training' });
process.stdout.write('not-json noise\\n');
process.stderr.write('trainer stderr note\\n');
const mode = ${JSON.stringify(mode)};
const finish = () => {
  emit({ type: 'progress', phase: 'train', progress: 1, message: 'done' });
  if (mode === 'fail') {
    fs.writeFileSync(resultPath, JSON.stringify({ ok: false, mode: 'train', error: 'boom' }));
    process.exit(1);
  }
  if (mode === 'noresult') process.exit(0);
  if (mode === 'hang') {
    process.on('SIGTERM', () => {
      fs.writeFileSync(resultPath, JSON.stringify({ ok: false, cancelled: true, error: 'cancelled' }));
      process.exit(130);
    });
    setInterval(() => {}, 1000);
    return;
  }
  fs.writeFileSync(resultPath, JSON.stringify({
    ok: true, mode: 'train', output: job.train.output, version: job.train.version,
    bytes: 42, layers: '20-35', rank: 4,
    metrics: { loss: 0.1, memory_gate_mean: 0.2, generic_gate_mean: 0.3, epochs: 1 },
    reloaded: true, elapsed_s: 0.01,
  }));
  process.exit(0);
};
setTimeout(finish, 20);
`;
  fs.writeFileSync(file, script);
  fs.chmodSync(file, 0o755);
  return file;
}

test('parseTrainerLine and parseTrainerResult', () => {
  assert.deepEqual(parseTrainerLine('{"type":"progress","phase":"train","progress":0.5,"message":"m"}'), {
    type: 'progress', phase: 'train', progress: 0.5, message: 'm',
  });
  assert.equal(parseTrainerLine('plain log line'), null);
  assert.equal(parseTrainerLine('{not json'), null);
  assert.equal(parseTrainerLine(''), null);
  assert.deepEqual(parseTrainerResult('{"ok":true,"version":"v1"}'), { ok: true, version: 'v1' });
  assert.deepEqual(parseTrainerResult('```json\n{"ok":true}\n```'), { ok: true });
  assert.deepEqual(parseTrainerResult('log\n{"ok":false,"error":"x"}\nend'), { ok: false, error: 'x' });
  assert.equal(parseTrainerResult('no json'), null);
  assert.equal(parseTrainerResult(null), null);
});

test('buildJob: digest turns, trainable memories with queries, generic ratio, version', () => {
  const env = makeEnv();
  try {
    const { ledger, config } = env;
    ledger.addTurn({ role: 'user', content: '我喜欢猫' });
    ledger.addTurn({ role: 'assistant', content: '记住了' });
    ledger.addTurn({ role: 'user', content: '已经消化' });
    ledger.markTurnsCapturedByIds([3], 'oldjob');
    const internal = ledger.createMemory({
      summary: '老大喜欢猫', detail: '叫年糕', category: '人物与关系', status: 'internalized', queries: ['猫', '宠物'],
    });
    const pinned = ledger.createMemory({ summary: '固定项', status: 'internalized', pinned: true });
    ledger.createMemory({ summary: '待确认', status: 'pending' });

    const job = buildJob(config, ledger, { jobId: 'job_abc', mode: 'full', version: 'v3', now: 1234 });
    assert.equal(job.job_id, 'job_abc');
    assert.equal(job.mode, 'full');
    assert.equal(job.state_dir, config.stateDir);
    assert.equal(job.result, jobPaths(config.stateDir, 'job_abc').result);
    assert.equal(job.cancel_file, jobPaths(config.stateDir, 'job_abc').cancel);
    assert.equal(job.api_base, config.apiBase);
    assert.equal(job.model, config.model);
    assert.equal(job.engine.memory_layers, '20-35');
    assert.equal(job.engine.memory_rank, 64);
    assert.equal(job.engine.base_model, config.model);
    assert.equal(job.settings.generic_ratio, 0.2);
    assert.equal(job.settings.epochs, 60);

    assert.deepEqual(job.digest.turns.map((t) => t.content), ['我喜欢猫', '记住了']);
    assert.equal(job.digest.existing_memories.length, 3);

    assert.equal(job.train.memories.length, 2);
    assert.deepEqual(job.train.memories.map((m) => m.id).sort(), [internal.id, pinned.id].sort());
    const cat = job.train.memories.find((m) => m.id === internal.id);
    assert.deepEqual(cat.queries, ['猫', '宠物']);
    assert.equal(job.train.generic_prompts.length, 1);
    assert.equal(job.train.output, path.join(config.stateDir, 'memory.safetensors'));
    assert.equal(job.train.version, 'v3');

    // Version defaults to the next snapshot version.
    const job2 = buildJob(config, ledger, { jobId: 'job_def', mode: 'train' });
    assert.equal(job2.train.version, 'v1');
    assert.equal(job2.digest, undefined);

    const digestOnly = buildJob(config, ledger, { jobId: 'job_ghi', mode: 'digest' });
    assert.equal(digestOnly.train, undefined);
    assert.equal(digestOnly.digest.turns.length, 2);
  } finally {
    env.cleanup();
  }
});

test('TrainerRunner: success spawns fake trainer, parses progress and result', async () => {
  const env = makeEnv();
  try {
    const { ledger, config } = env;
    ledger.addTurn({ role: 'user', content: 'hello' });
    ledger.createMemory({ summary: '老大喜欢猫', status: 'internalized', queries: ['猫'] });
    config.trainerPython = makeFakeTrainer(env, 'success');
    const runner = new TrainerRunner({ getConfig: () => config, ledger, now: () => 1000 });
    assert.equal(runner.isActive(), false);

    const phases = [];
    const promise = runner.run('full');
    assert.equal(runner.isActive(), true);
    assert.throws(() => runner.run('full'), /already running/);
    const timer = setInterval(() => {
      const state = runner.getState();
      if (state.phase) phases.push(state.phase);
    }, 5);
    const outcome = await promise;
    clearInterval(timer);

    assert.equal(outcome.ok, true);
    assert.equal(outcome.cancelled, false);
    assert.equal(outcome.error, null);
    assert.equal(outcome.mode, 'full');
    assert.equal(outcome.result.version, 'v1');
    assert.equal(outcome.result.metrics.loss, 0.1);
    assert.equal(runner.isActive(), false);
    const state = runner.getState();
    assert.equal(state.active, false);
    assert.equal(state.phase, 'done');
    assert.equal(state.progress, 1);
    assert.equal(state.cancelled, false);

    // The job file was written per contract.
    const paths = jobPaths(config.stateDir, outcome.jobId);
    const job = JSON.parse(fs.readFileSync(paths.job, 'utf8'));
    assert.equal(job.job_id, outcome.jobId);
    assert.equal(job.digest.turns.length, 1);
    assert.equal(job.train.memories.length, 1);
    assert.equal(job.train.memories[0].queries[0], '猫');
    // Cancel marker is cleaned up.
    assert.equal(fs.existsSync(paths.cancel), false);
  } finally {
    env.cleanup();
  }
});

test('TrainerRunner: failure result produces error with trainer message', async () => {
  const env = makeEnv();
  try {
    const { ledger, config } = env;
    config.trainerPython = makeFakeTrainer(env, 'fail');
    const runner = new TrainerRunner({ getConfig: () => config, ledger, now: () => 1000 });
    const outcome = await runner.run('train');
    assert.equal(outcome.ok, false);
    assert.equal(outcome.cancelled, false);
    assert.equal(outcome.error, 'boom');
    assert.equal(runner.getState().phase, 'error');
    assert.equal(runner.getState().error, 'boom');
  } finally {
    env.cleanup();
  }
});

test('TrainerRunner: exit 0 without result file reports invalid result', async () => {
  const env = makeEnv();
  try {
    const { ledger, config } = env;
    config.trainerPython = makeFakeTrainer(env, 'noresult');
    const runner = new TrainerRunner({ getConfig: () => config, ledger, now: () => 1000 });
    const outcome = await runner.run('train');
    assert.equal(outcome.ok, false);
    assert.equal(outcome.error, 'trainer exited 0 without a valid result file');
    assert.equal(runner.isActive(), false);
  } finally {
    env.cleanup();
  }
});

test('TrainerRunner: cancel writes cancel file, SIGTERM and resolves cancelled', async () => {
  const env = makeEnv();
  try {
    const { ledger, config } = env;
    config.trainerPython = makeFakeTrainer(env, 'hang');
    const runner = new TrainerRunner({ getConfig: () => config, ledger, now: () => 1000, cancelGraceMs: 2000 });
    const promise = runner.run('train');
    // Wait until the child is registered.
    for (let i = 0; i < 100 && !runner.current; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    assert.ok(runner.current);
    const cancelFile = jobPaths(config.stateDir, runner.current.jobId).cancel;
    assert.equal(runner.cancel(), true);
    assert.equal(runner.cancel(), true, 'second cancel is idempotent');
    assert.equal(fs.existsSync(cancelFile), true);
    assert.equal(runner.getState().cancelled, true);

    const outcome = await promise;
    assert.equal(outcome.ok, false);
    assert.equal(outcome.cancelled, true);
    assert.equal(outcome.error, 'cancelled');
    assert.equal(runner.getState().phase, 'cancelled');
    assert.equal(runner.isActive(), false);
    assert.equal(fs.existsSync(cancelFile), false);
    assert.equal(runner.cancel(), false, 'nothing to cancel after finish');
  } finally {
    env.cleanup();
  }
});

test('TrainerRunner: spawn failure resolves with error instead of throwing', async () => {
  const env = makeEnv();
  try {
    const { ledger, config } = env;
    config.trainerPython = path.join(env.dir, 'does-not-exist');
    const runner = new TrainerRunner({ getConfig: () => config, ledger, now: () => 1000 });
    const outcome = await runner.run('digest');
    assert.equal(outcome.ok, false);
    assert.match(outcome.error, /spawn|process error/i);
    assert.equal(runner.isActive(), false);
  } finally {
    env.cleanup();
  }
});
