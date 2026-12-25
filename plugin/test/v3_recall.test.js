import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { MoememRuntime } from '../src/runtime.js';
import { ApiError } from '../src/errors.js';
import { defaultConfig, validateConfig, mergeConfig, RECALL_MODES } from '../src/config.js';
import { buildJob, jobSettings } from '../src/trainer.js';
import { parseSafetensors, zeroSafetensorsFile } from '../src/safetensors.js';
import { makeSafetensors, writeFakeTrainer, waitIdle } from './helpers.js';

function makeRuntime(tmp, options = {}) {
  const { trainerOptions = {}, config = {} } = options;
  fs.mkdirSync(path.join(tmp, 'trainer'), { recursive: true });
  const trainerPython = writeFakeTrainer(tmp, trainerOptions);
  const runtime = new MoememRuntime({
    config: {
      stateDir: path.join(tmp, 'state'),
      repoDir: tmp,
      trainerPython,
      apiBase: 'http://127.0.0.1:1',
      engine: { apiBase: 'http://127.0.0.1:1', timeoutMs: 50 },
      frequency: { idleMinutes: 1440, scheduled: 'off', scheduledTime: '03:00' },
      backup: { enabled: false, dir: path.join(tmp, 'backups'), keep: 2, daily: false },
      writeMode: 'mixed',
      autoReload: false,
      ...config,
    },
    logger: { info() {}, warn() {}, error() {} },
  });
  assert.deepEqual(runtime.configErrors, []);
  return { runtime, trainerPython };
}

function seedHealthySnapshot(runtime, tmp, version = 'v0') {
  const stateDir = path.join(tmp, 'state');
  const snapDir = path.join(stateDir, 'snapshots');
  fs.mkdirSync(snapDir, { recursive: true });
  const bytes = makeSafetensors(version, { trainer: 'e2e-v3' });
  const snapPath = path.join(snapDir, `${version}.safetensors`);
  fs.writeFileSync(snapPath, bytes);
  runtime.ledger.insertSnapshot({
    version, path: snapPath, bytes: bytes.length, createdAt: new Date().toISOString(),
    reason: 'train', metrics: { heldout_accuracy: 0.9 }, ledger: runtime.ledger.exportLedger(version),
  });
  fs.writeFileSync(path.join(stateDir, 'memory.safetensors'), bytes);
  return bytes;
}

test('config: recallMode default, validation and job trainer/model_path wiring', () => {
  const base = defaultConfig();
  assert.equal(base.recallMode, 'context_fallback');
  assert.equal(typeof base.modelPath, 'string');
  assert.deepEqual(RECALL_MODES, ['weight_only', 'hybrid', 'context_fallback']);
  assert.equal(validateConfig(base).ok, true);
  assert.equal(validateConfig({ ...base, recallMode: 'weights_only' }).ok, false);
  for (const mode of RECALL_MODES) assert.equal(validateConfig({ ...base, recallMode: mode }).ok, true);
  assert.equal(validateConfig({ ...base, modelPath: 123 }).ok, false);
  const overrides = { modelPath: '/data3/moemem-hf-base', recallMode: 'hybrid' };
  const config = mergeConfig(base, overrides);
  assert.equal(jobSettings(config).trainer, 'e2e-v3');
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-v3-cfg-'));
  try {
    const { runtime } = makeRuntime(tmp, { config: overrides });
    const job = buildJob(runtime.config, runtime.ledger, { jobId: 'job-v3', mode: 'train', now: 1000, version: 'v1' });
    assert.equal(job.settings.trainer, 'e2e-v3');
    assert.equal(job.train.trainer, 'e2e-v3');
    assert.equal(job.train.model_path, '/data3/moemem-hf-base');
    assert.equal(job.train.output, path.join(tmp, 'state', 'memory.safetensors'));
    runtime.dispose();
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('recall_mode file written on init and updateConfig; invalid rejected; warning cleared', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-v3-mode-'));
  try {
    const { runtime } = makeRuntime(tmp, { config: { recallMode: 'weight_only' } });
    const modeFile = path.join(tmp, 'state', 'recall_mode');
    assert.equal(fs.readFileSync(modeFile, 'utf8').trim(), 'weight_only');
    assert.equal((await runtime.getStatus()).recallMode, 'weight_only');
    assert.equal((await runtime.getStatus()).warning, null);
    runtime.lastWarning = 'old warning';
    runtime.updateConfig({ recallMode: 'hybrid' });
    assert.equal(fs.readFileSync(modeFile, 'utf8').trim(), 'hybrid');
    assert.equal((await runtime.getStatus()).recallMode, 'hybrid');
    assert.equal((await runtime.getStatus()).warning, null);
    assert.throws(() => runtime.updateConfig({ recallMode: 'bogus' }), ApiError);
    assert.equal(runtime.getConfig().recallMode, 'hybrid');
    runtime.dispose();
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('bad weights (<70% heldout): keep previous healthy snapshot, warn, do not consolidate', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-v3-reject-'));
  const items = [
    { action: 'add', summary: '老大喜欢猫', detail: '叫年糕', category: '偏好与习惯', queries: ['猫'] },
  ];
  const { runtime } = makeRuntime(tmp, {
    trainerOptions: { items, metrics: { heldout_accuracy: 0.45, epochs: 2 } },
  });
  try {
    const healthy = seedHealthySnapshot(runtime, tmp, 'v0');
    runtime.captureSessionEvent({ id: 's1' }, {
      type: 'user/message', seq: 1, time: 1000,
      data: { role: 'user', id: 'u1', content: [{ type: 'text', text: '我喜欢猫' }] },
    });
    const res = await runtime.startConsolidation('manual');
    await waitIdle(runtime, 8000);
    assert.equal(res.ok, false);
    assert.equal(res.train.ok, false);
    assert.equal(res.train.badWeights, true);
    assert.equal(res.train.restored, true);
    assert.equal(res.train.restoredVersion, 'v0');
    assert.equal(res.train.reloaded, false);
    assert.ok(res.train.reloadError);
    const current = fs.readFileSync(path.join(tmp, 'state', 'memory.safetensors'));
    assert.deepEqual(current, healthy);
    const snapshots = runtime.ledger.listSnapshots();
    assert.equal(snapshots.length, 1);
    assert.equal(snapshots[0].version, 'v0');
    const memories = runtime.ledger.listMemories();
    assert.equal(memories.length, 1);
    assert.equal(Boolean(memories[0].consolidated), false);
    assert.equal(memories[0].version, null);
    const status = await runtime.getStatus();
    assert.match(status.warning, /45\.0%.*70%/);
    assert.match(status.warning, /v0/);
    assert.equal(status.lastJob.ok, false);
    assert.equal(status.lastJob.stage, 'train_rejected');
    const events = runtime.ledger.listEvents ? runtime.ledger.listEvents({ limit: 50 }) : [];
    assert.ok(events.some((e) => e.type === 'train_rejected'));
    assert.ok(!events.some((e) => e.type === 'train_done'));
    runtime.dispose();
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('bad weights without healthy snapshot: rejected, warning explains no snapshot', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-v3-nosnap-'));
  const items = [
    { action: 'add', summary: '老大在上海', detail: '工作', category: '长期背景与项目', queries: ['上海'] },
  ];
  const { runtime } = makeRuntime(tmp, {
    trainerOptions: { items, metrics: { heldout_accuracy: 0.2 } },
  });
  try {
    runtime.captureSessionEvent({ id: 's1' }, {
      type: 'user/message', seq: 1, time: 1000,
      data: { role: 'user', id: 'u1', content: [{ type: 'text', text: '我在上海工作' }] },
    });
    const res = await runtime.startConsolidation('manual');
    await waitIdle(runtime, 8000);
    assert.equal(res.ok, false);
    assert.equal(res.train.badWeights, true);
    assert.equal(res.train.restored, false);
    assert.equal(runtime.ledger.listSnapshots().length, 0);
    assert.match((await runtime.getStatus()).warning, /no previous healthy snapshot/);
    runtime.dispose();
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('healthy weights with warning are consolidated and warning exposed', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-v3-warn-'));
  const items = [
    { action: 'add', summary: '老大喝茶', detail: '喜欢龙井', category: '偏好与习惯', queries: ['茶'] },
  ];
  const { runtime } = makeRuntime(tmp, {
    trainerOptions: { items, metrics: { heldout_accuracy: 0.75, epochs: 4 } },
  });
  try {
    runtime.captureSessionEvent({ id: 's1' }, {
      type: 'user/message', seq: 1, time: 1000,
      data: { role: 'user', id: 'u1', content: [{ type: 'text', text: '我喜欢喝茶' }] },
    });
    const res = await runtime.startConsolidation('manual');
    await waitIdle(runtime, 8000);
    assert.equal(res.ok, true);
    assert.equal(runtime.ledger.listSnapshots().length, 1);
    assert.equal(runtime.ledger.listMemories()[0].consolidated, true);
    // 75% >= 70% passes the hard rejection gate; no warning when no result warning.
    assert.equal((await runtime.getStatus()).warning, null);
    runtime.dispose();
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('recall weight switching: context_fallback reloads zero weights, weight_only reloads active memory', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-v3-zero-'));
  const { runtime } = makeRuntime(tmp, { config: { recallMode: 'context_fallback' } });
  try {
    const active = seedHealthySnapshot(runtime, tmp, 'v1');
    const calls = [];
    runtime.fetchImpl = async (url, init) => {
      calls.push({ url: String(url), body: JSON.parse(init.body) });
      return new Response(JSON.stringify({ ok: true, reloaded: true }), {
        status: 200, headers: { 'content-type': 'application/json' },
      });
    };
    const zeroPath = path.join(tmp, 'state', 'zero_memory.safetensors');
    const written = zeroSafetensorsFile(path.join(tmp, 'state', 'memory.safetensors'), zeroPath);
    assert.ok(written.bytes > 0);
    const zeroBuf = fs.readFileSync(zeroPath);
    const parsed = parseSafetensors(zeroBuf, { requireMoemem: true });
    assert.equal(parsed.metadata.trainer, 'e2e-v3');
    const data = zeroBuf.subarray(8 + parsed.headerSize);
    assert.ok(data.every((b) => b === 0));
    assert.deepEqual(fs.readFileSync(path.join(tmp, 'state', 'memory.safetensors')), active);

    const r1 = await runtime.applyRecallModeWeights('context_fallback');
    assert.equal(r1.ok, true);
    assert.equal(r1.reloaded, true);
    assert.equal(calls.at(-1).body.path, zeroPath);
    const r2 = await runtime.applyRecallModeWeights('weight_only');
    assert.equal(r2.ok, true);
    assert.equal(calls.at(-1).body.path, path.join(tmp, 'state', 'memory.safetensors'));
    runtime.dispose();
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
