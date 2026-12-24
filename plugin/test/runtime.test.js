import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { MoememRuntime, extractContentText } from '../src/runtime.js';
import { parseSafetensors, validateLedgerExport, MOEMEM_FORMAT } from '../src/safetensors.js';
import { createBackup, listBackups, backupStamp } from '../src/backup.js';
import { writeFakeTrainer, makeSafetensors, waitFor, waitIdle } from './helpers.js';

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
      engine: { apiBase: 'http://127.0.0.1:1', timeoutMs: 100 },
      frequency: { idleMinutes: 1440, scheduled: 'off', scheduledTime: '03:00' },
      backup: { enabled: false, dir: path.join(tmp, 'backups'), keep: 2, daily: false },
      writeMode: 'mixed',
      autoReload: false,
      ...config,
    },
    logger: { info() {}, warn() {}, error() {} },
  });
  assert.deepEqual(runtime.configErrors, [], 'test config should be valid');
  return { runtime, trainerPython };
}

function userEvent(text, time = Date.now()) {
  return {
    type: 'user/message', seq: 1, time,
    data: { role: 'user', id: 'u1', content: [{ type: 'text', text }] },
  };
}

function assistantEvent(text, time = Date.now()) {
  return {
    type: 'assistant/message', seq: 2, time,
    data: { turn: 1, step: 1, message: { role: 'assistant', content: [{ type: 'text', text }] }, stream: false },
  };
}

test('extractContentText: strings, text blocks, ignores tool/image blocks', () => {
  assert.equal(extractContentText('hi'), 'hi');
  assert.equal(extractContentText([{ type: 'text', text: 'a' }, { type: 'tool_use', text: 'x' }, { type: 'text', text: 'b' }]), 'a\nb');
  assert.equal(extractContentText([{ type: 'image' }]), '');
  assert.equal(extractContentText(null), '');
  assert.equal(extractContentText([null, 'str', { type: 'text', text: 5 }]), '');
});

test('capture: stores user/assistant text, filters paused/incognito/empty/tool/oversized', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-rt-'));
  const { runtime } = makeRuntime(tmp);
  try {
    const session = { id: 'sess-1' };
    assert.equal(runtime.captureSessionEvent(session, userEvent('我喜欢猫')), true);
    assert.equal(runtime.captureSessionEvent(session, assistantEvent('记住啦')), true);
    assert.equal(runtime.captureSessionEvent(session, userEvent('   ')), false);
    assert.equal(runtime.captureSessionEvent(session, userEvent([{ type: 'tool_result', content: 'x' }])), false);
    assert.equal(runtime.captureSessionEvent(session, { type: 'tool/result', data: { text: 'x' } }), false);
    assert.equal(runtime.captureSessionEvent(session, { type: 'user/message', data: { content: [{ type: 'image' }] } }), false);
    assert.equal(runtime.captureSessionEvent(session, { type: 'assistant/message', data: { message: { content: 'string content works' } } }), true);
    assert.equal(runtime.captureSessionEvent(session, userEvent('x'.repeat(5000))), true);

    let turns = runtime.ledger.listTurns({ limit: 50 });
    assert.equal(turns.length, 4);
    assert.deepEqual(turns.map((t) => t.role), ['user', 'assistant', 'assistant', 'user']);
    assert.equal(turns[0].content, '我喜欢猫');
    assert.equal(turns[0].sessionId, 'sess-1');
    assert.equal(turns[3].content.length, 4000);

    // Paused skips
    runtime.setPaused(true);
    assert.equal(runtime.captureSessionEvent(session, userEvent('暂停时的消息')), false);
    runtime.setPaused(false);

    // Global incognito skips
    runtime.setIncognito(true);
    assert.equal(runtime.captureSessionEvent(session, userEvent('无痕模式')), false);
    runtime.setIncognito(false);

    // Per-session incognito skips only that session
    runtime.setIncognito(true, 'sess-2');
    assert.equal(runtime.captureSessionEvent({ id: 'sess-2' }, userEvent('秘密会话')), false);
    assert.equal(runtime.captureSessionEvent({ id: 'sess-1' }, userEvent('普通会话')), true);
    runtime.setIncognito(false, 'sess-2');

    turns = runtime.ledger.listTurns({ limit: 50 });
    assert.equal(turns.length, 5);
    assert.equal(turns[4].content, '普通会话');

    // captureEnabled=false disables capture entirely
    runtime.config.captureEnabled = false;
    assert.equal(runtime.captureSessionEvent(session, userEvent('关闭采集')), false);
  } finally {
    runtime.dispose();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('mixed mode consolidation: non-sensitive internalized, sensitive pending, train creates v1 snapshot', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-rt-'));
  const items = [
    { action: 'add', summary: '老大喜欢猫', detail: '叫年糕', category: '偏好与习惯', queries: ['猫', '宠物'] },
    { action: 'add', summary: '老大的密码是 hunter2', sensitive: true, category: '待消化队列' },
    { action: 'add', summary: '老大在杭州工作', category: '长期背景与项目' },
  ];
  const { runtime } = makeRuntime(tmp, { trainerOptions: { items }, config: { writeMode: 'mixed' } });
  try {
    runtime.captureSessionEvent({ id: 's1' }, userEvent('我喜欢猫，住在杭州', 1000));
    runtime.captureSessionEvent({ id: 's1' }, assistantEvent('好的', 1001));

    const result = await runtime.startConsolidation('manual');
    await waitIdle(runtime, 8000);

    assert.equal(result.ok, true);
    const memories = runtime.ledger.listMemories();
    assert.equal(memories.length, 3);
    const bySummary = new Map(memories.map((m) => [m.summary, m]));
    assert.equal(bySummary.get('老大喜欢猫').status, 'internalized');
    assert.equal(bySummary.get('老大在杭州工作').status, 'internalized');
    assert.equal(bySummary.get('老大的密码是 hunter2').status, 'pending');
    assert.deepEqual(bySummary.get('老大喜欢猫').queries, ['猫', '宠物']);

    // Pending turns were marked captured.
    const pendingTurns = runtime.ledger.listTurns({ captured: false, limit: 50 });
    assert.equal(pendingTurns.length, 0);

    // Snapshot v1 + ledger export + memory.safetensors.
    const stateDir = path.join(tmp, 'state');
    const snapFile = path.join(stateDir, 'snapshots', 'v1.safetensors');
    const ledgerFile = path.join(stateDir, 'snapshots', 'v1.json');
    assert.ok(fs.existsSync(snapFile));
    assert.ok(fs.existsSync(ledgerFile));
    const parsed = parseSafetensors(fs.readFileSync(snapFile), { requireMoemem: true });
    assert.equal(parsed.metadata.format, MOEMEM_FORMAT);
    assert.equal(parsed.metadata.version, 'v1');
    const exported = JSON.parse(fs.readFileSync(ledgerFile, 'utf8'));
    assert.doesNotThrow(() => validateLedgerExport(exported));
    assert.equal(exported.version, 'v1');
    assert.equal(exported.memories.length, 3);
    assert.ok(fs.existsSync(path.join(stateDir, 'memory.safetensors')));
    assert.deepEqual(fs.readFileSync(path.join(stateDir, 'memory.safetensors')), fs.readFileSync(snapFile));

    const snapshots = runtime.ledger.listSnapshots();
    assert.equal(snapshots.length, 1);
    assert.equal(snapshots[0].version, 'v1');
    assert.equal(snapshots[0].reason, 'train');

    // Job JSON: train includes internalized + pinned memories with queries.
    const jobsDir = path.join(stateDir, 'jobs');
    const jobs = fs.readdirSync(jobsDir).filter((name) => name.endsWith('.json') && !name.endsWith('.result.json') && !name.endsWith('.job.json'));
    assert.ok(jobs.length >= 2);
    const trainJobs = jobs
      .map((name) => JSON.parse(fs.readFileSync(path.join(jobsDir, name), 'utf8')))
      .filter((job) => job.mode === 'train' || job.mode === 'full');
    assert.equal(trainJobs.length, 1);
    const trainJob = trainJobs[0];
    assert.equal(trainJob.train.memories.length, 2);
    assert.deepEqual(
      trainJob.train.memories.map((m) => m.summary).sort(),
      ['老大喜欢猫', '老大在杭州工作'].sort(),
    );
    assert.ok(trainJob.train.memories.every((m) => typeof m.pinned === 'boolean'));
    assert.deepEqual(trainJob.train.memories.find((m) => m.summary === '老大喜欢猫').queries, ['猫', '宠物']);
    assert.equal(trainJob.train.version, 'v1');
    assert.equal(trainJob.settings.generic_ratio, 0.2);

    // Events recorded.
    const eventTypes = runtime.ledger.listEvents(50).map((e) => e.type);
    assert.ok(eventTypes.includes('digest_done'));
    assert.ok(eventTypes.includes('train_done'));
    assert.ok(eventTypes.includes('digest_add'));

    const status = await runtime.getStatus();
    assert.equal(status.version, 'v1');
    assert.equal(status.ledger.total, 3);
    assert.equal(status.ledger.pending, 1);
    assert.equal(status.state, 'ready');
  } finally {
    runtime.dispose();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('confirm mode: all items pending, no training or snapshot', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-rt-'));
  const items = [
    { action: 'add', summary: '偏好一', category: '偏好与习惯' },
    { action: 'add', summary: '偏好二', category: '偏好与习惯' },
  ];
  const { runtime } = makeRuntime(tmp, { trainerOptions: { items }, config: { writeMode: 'confirm' } });
  try {
    runtime.captureSessionEvent({ id: 's1' }, userEvent('记住这些'));
    await runtime.startConsolidation('manual');
    await waitIdle(runtime, 8000);

    const memories = runtime.ledger.listMemories();
    assert.equal(memories.length, 2);
    assert.ok(memories.every((m) => m.status === 'pending'));
    assert.equal(runtime.ledger.listSnapshots().length, 0);
    assert.equal((await runtime.getStatus()).version, null);

    // Confirming a pending memory starts the training queue (autoReload=false only skips engine reload).
    const confirmed = runtime.confirmMemory(memories[0].id);
    assert.equal(confirmed.status, 'internalized');
    assert.equal(confirmed.confirmations, 1);
    await waitFor(() => runtime.trainer.isActive() || runtime.ledger.listSnapshots().length === 1, { timeoutMs: 8000, label: 'train after confirm' });
    await waitIdle(runtime, 8000);
    assert.equal(runtime.ledger.listSnapshots().length, 1);
    assert.equal(runtime.ledger.listSnapshots()[0].version, 'v1');
  } finally {
    runtime.dispose();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('cancel job: running trainer is cancelled and runtime recovers', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-rt-'));
  const { runtime } = makeRuntime(tmp, { trainerOptions: { hang: true } });
  try {
    runtime.captureSessionEvent({ id: 's1' }, userEvent('慢慢整理'));
    const run = runtime.startConsolidation('manual');
    await waitFor(() => runtime.trainer.isActive(), { timeoutMs: 5000, label: 'trainer active' });
    const cancel = runtime.cancelJob();
    assert.equal(cancel.cancelled, true);
    const result = await run;
    await waitIdle(runtime, 8000);
    assert.equal(result.cancelled, true);
    assert.equal(result.ok, false);
    const status = await runtime.getStatus();
    assert.equal(status.state, 'error');
    assert.equal(status.lastError.cancelled, true);
    const events = runtime.ledger.listEvents(50).map((e) => e.type);
    assert.ok(events.includes('cancel_requested'));
    assert.ok(events.includes('digest_cancelled'));

    // Turns remain pending and a new job can start.
    assert.equal(runtime.ledger.listTurns({ captured: false }).length, 1);
    const next = runtime.startConsolidation('manual');
    await waitFor(() => runtime.trainer.isActive(), { timeoutMs: 5000, label: 'second trainer active' });
    assert.equal(runtime.cancelJob().cancelled, true);
    await next;
    await waitIdle(runtime, 8000);
  } finally {
    runtime.dispose();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('backup rotation keeps newest N and removes older files', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-rt-'));
  const { runtime } = makeRuntime(tmp);
  try {
    const stateDir = path.join(tmp, 'state');
    fs.mkdirSync(stateDir, { recursive: true });
    fs.writeFileSync(path.join(stateDir, 'memory.safetensors'), makeSafetensors('v1'));
    const dir = path.join(tmp, 'backups');
    const settings = { dir, keep: 2, daily: false };
    const base = Date.UTC(2026, 0, 1, 12, 0, 0);
    const created = [];
    for (let i = 0; i < 4; i += 1) {
      const result = createBackup({ stateDir, db: runtime.db, settings, now: base + i * 1000 });
      assert.equal(result.files.length, 2); // db + safetensors (no config.json)
      created.push(result);
    }
    assert.equal(created[0].removed.length, 0);
    assert.equal(created[2].removed.length, 2);
    assert.equal(created[2].kept, 2);
    const backups = listBackups(dir);
    assert.equal(backups.length, 2);
    assert.deepEqual(backups.map((b) => b.name), [
      `moemem-${backupStamp(base + 3000)}.db`,
      `moemem-${backupStamp(base + 2000)}.db`,
    ]);
    assert.equal(fs.existsSync(path.join(dir, `moemem-${backupStamp(base)}.safetensors`)), false);
    assert.ok(fs.existsSync(path.join(dir, `moemem-${backupStamp(base + 3000)}.safetensors`)));
    // Backup DB is a readable SQLite database containing the ledger schema.
    const backupDb = fs.readFileSync(path.join(dir, `moemem-${backupStamp(base + 3000)}.db`));
    assert.equal(backupDb.subarray(0, 16).toString('utf8'), 'SQLite format 3\u0000');
  } finally {
    runtime.dispose();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('snapshot export/import validation: safetensors header and ledger shape', () => {
  const valid = parseSafetensors(makeSafetensors('v2'), { requireMoemem: true });
  assert.equal(valid.metadata.format, 'moemem-1');
  assert.equal(valid.metadata.version, 'v2');
  assert.equal(valid.tensors.w.dtype, 'F32');
  assert.deepEqual(valid.tensors.w.shape, [1]);
  assert.deepEqual(valid.tensors.w.dataOffsets, [0, 4]);

  assert.throws(() => parseSafetensors(Buffer.from('garbage'), { requireMoemem: true }), /too short/);
  assert.throws(() => parseSafetensors(Buffer.alloc(8), { requireMoemem: true }), /too short|header/i);
  const noMeta = (() => {
    const header = { w: { dtype: 'F32', shape: [1], data_offsets: [0, 4] } };
    let json = JSON.stringify(header);
    while (json.length % 8 !== 0) json += ' ';
    const buf = Buffer.alloc(8 + json.length + 4);
    buf.writeBigUInt64LE(BigInt(json.length), 0);
    buf.write(json, 8, 'utf8');
    return buf;
  })();
  assert.throws(() => parseSafetensors(noMeta, { requireMoemem: true }), /metadata/i);
  assert.throws(() => parseSafetensors(makeSafetensors('v1', { format: 'other-1' }), { requireMoemem: true }), /moemem-1/);

  assert.doesNotThrow(() => validateLedgerExport({ memories: [] }));
  assert.doesNotThrow(() => validateLedgerExport({ version: 'v1', memories: [{ summary: 'x' }] }));
  assert.doesNotThrow(() => validateLedgerExport({ memories: [] }, { requireMemories: false }));
  assert.throws(() => validateLedgerExport(null), /invalid ledger/);
  assert.throws(() => validateLedgerExport({}), /memories must be an array/);
  assert.throws(() => validateLedgerExport({ memories: 'nope' }), /memories must be an array/);
  assert.throws(() => validateLedgerExport({ memories: [{}] }), /needs a summary/);
  assert.throws(() => validateLedgerExport({ memories: [{ summary: '  ' }] }), /needs a summary/);
});
