import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import {
  openDatabase, closeDatabase, SCHEMA_VERSION, MEMORY_V2_COLUMNS,
} from '../src/db.js';
import {
  Ledger, isTrainableMemory, memoryGateReason, ENTRY_STRENGTH,
  DECAY_FLOOR, DECAY_DAYS, MAX_STRENGTH, PINNED_MIN_STRENGTH,
} from '../src/ledger.js';
import { mergeDigest, normalizeDigestItems } from '../src/digest-merge.js';
import { defaultConfig, validateConfig } from '../src/config.js';
import {
  buildJob, selectReplayMemories, DEFAULT_REPLAY_K,
} from '../src/trainer.js';
import { MoememRuntime } from '../src/runtime.js';
import { routeApi } from '../src/http.js';
import { writeFakeTrainer, waitIdle } from './helpers.js';

const DAY_MS = 86400000;

function withLedger(fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-v2-'));
  const db = openDatabase(path.join(dir, 'moemem.db'));
  const ledger = new Ledger(db);
  try {
    return fn({ dir, db, ledger });
  } finally {
    closeDatabase(db);
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test('schema v1 -> v2 migration preserves rows and adds documented defaults', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-migrate-'));
  const dbPath = path.join(dir, 'moemem.db');
  try {
    const old = new DatabaseSync(dbPath);
    old.exec(`
      CREATE TABLE memories (
        id TEXT PRIMARY KEY, summary TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '',
        category TEXT NOT NULL DEFAULT '待消化队列', status TEXT NOT NULL DEFAULT 'pending',
        pinned INTEGER NOT NULL DEFAULT 0, sensitive INTEGER NOT NULL DEFAULT 0,
        confirmations INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        last_used_at TEXT, queries_json TEXT NOT NULL DEFAULT '[]', history_json TEXT NOT NULL DEFAULT '[]',
        version TEXT
      );
    `);
    old.prepare(`INSERT INTO memories
      (id, summary, detail, category, status, pinned, sensitive, confirmations,
       created_at, updated_at, last_used_at, queries_json, history_json, version)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).run(
      'm_old', '旧记忆', '旧详情', '人物与关系', 'internalized', 0, 0, 2,
      '2025-01-01T00:00:00.000Z', '2025-01-02T00:00:00.000Z', '2025-01-03T00:00:00.000Z',
      '["旧问题"]', '["更早的摘要"]', 'v1',
    );
    old.prepare(`INSERT INTO memories
      (id, summary, detail, category, status, pinned, sensitive, confirmations,
       created_at, updated_at, last_used_at, queries_json, history_json, version)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).run(
      'm_pinned', '固定旧记忆', '', '偏好与习惯', 'internalized', 1, 0, 1,
      '2025-01-01T00:00:00.000Z', '2025-01-02T00:00:00.000Z', '2025-01-03T00:00:00.000Z',
      '[]', '[]', null,
    );
    old.close();

    const db = openDatabase(dbPath);
    const columns = db.prepare('PRAGMA table_info(memories)').all().map((row) => row.name);
    for (const [column] of MEMORY_V2_COLUMNS) assert.ok(columns.includes(column), column);
    assert.equal(db.prepare('PRAGMA user_version').get().user_version, SCHEMA_VERSION);
    assert.equal(SCHEMA_VERSION, 2);

    const ledger = new Ledger(db);
    const rows = ledger.listMemories();
    assert.equal(rows.length, 2, 'all v1 rows are preserved');
    const oldRow = ledger.getMemory('m_old');
    assert.equal(oldRow.summary, '旧记忆');
    assert.equal(oldRow.detail, '旧详情');
    assert.equal(oldRow.confirmations, 2);
    assert.deepEqual(oldRow.queries, ['旧问题']);
    assert.deepEqual(oldRow.history, ['更早的摘要']);
    assert.equal(oldRow.version, 'v1');
    assert.equal(oldRow.importance, 3);
    assert.equal(oldRow.mentions, 1);
    assert.equal(oldRow.strength, 1.0);
    assert.deepEqual(oldRow.entities, []);
    assert.equal(oldRow.consolidated, false);
    assert.equal(oldRow.sourceIds.length, 0);

    const pinnedRow = ledger.getMemory('m_pinned');
    assert.equal(pinnedRow.pinned, true);
    assert.ok(pinnedRow.strength >= PINNED_MIN_STRENGTH);
    closeDatabase(db);

    // Re-opening is idempotent and keeps data intact.
    const again = openDatabase(dbPath);
    assert.equal(new Ledger(again).listMemories().length, 2);
    closeDatabase(again);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('Ebbinghaus decay: non-pinned formula, 1-day grace, floor and pinned immunity', () => {
  withLedger(({ ledger }) => {
    const now = Date.parse('2026-06-01T00:00:00.000Z');
    const old = ledger.createMemory({
      summary: '31 天未用', status: 'internalized', importance: 4, strength: 4.0,
      lastUsedAt: new Date(now - 31 * DAY_MS).toISOString(),
    });
    const recent = ledger.createMemory({
      summary: '12 小时前用过', status: 'internalized', importance: 4, strength: 4.0,
      lastUsedAt: new Date(now - 12 * 3600000).toISOString(),
    });
    const floor = ledger.createMemory({
      summary: '很久没用', status: 'internalized', importance: 4, strength: 0.06,
      lastUsedAt: new Date(now - 400 * DAY_MS).toISOString(),
    });
    const pinned = ledger.createMemory({
      summary: '固定项', status: 'internalized', pinned: true, strength: 4.0,
      lastUsedAt: new Date(now - 31 * DAY_MS).toISOString(),
    });

    const result = ledger.decayMemories({ now });
    assert.equal(result.decayed, 2);
    const expected = 4.0 * Math.exp(-31 / DECAY_DAYS);
    assert.ok(Math.abs(ledger.getMemory(old.id).strength - expected) < 1e-9);
    assert.equal(ledger.getMemory(recent.id).strength, 4.0, 'within 1-day grace');
    assert.equal(ledger.getMemory(floor.id).strength, DECAY_FLOOR);
    assert.equal(ledger.getMemory(pinned.id).strength, 4.0, 'pinned is immune');

    // Same timestamp is idempotent; a later cycle compounds from the last decay.
    const again = ledger.decayMemories({ now });
    assert.equal(again.decayed, 0);
    assert.ok(Math.abs(ledger.getMemory(old.id).strength - expected) < 1e-9);
    ledger.decayMemories({ now: now + 30 * DAY_MS });
    assert.ok(Math.abs(
      ledger.getMemory(old.id).strength - 4.0 * Math.exp(-61 / DECAY_DAYS),
    ) < 1e-9);
  });
});

test('entry gate filters trainable memories and reports the reason', () => {
  withLedger(({ ledger }) => {
    const pinned = ledger.createMemory({ summary: 'pinned', status: 'internalized', pinned: true });
    const important = ledger.createMemory({
      summary: 'important', status: 'internalized', importance: 3, strength: 0.6,
    });
    const mentioned = ledger.createMemory({
      summary: 'mentioned', status: 'internalized', importance: 1, mentions: 2, strength: 0.6,
    });
    const lowImportance = ledger.createMemory({
      summary: 'low importance', status: 'internalized', importance: 2, strength: 1.0, mentions: 1,
    });
    const lowStrength = ledger.createMemory({
      summary: 'low strength', status: 'internalized', importance: 5, mentions: 3, strength: 0.59,
    });
    const pending = ledger.createMemory({
      summary: 'pending', status: 'pending', importance: 5, strength: 5.0, mentions: 9,
    });
    const archived = ledger.createMemory({ summary: 'archived', status: 'internalized' });
    ledger.updateMemory(archived.id, { status: 'archived' });

    assert.equal(memoryGateReason(pinned), 'pinned');
    assert.equal(memoryGateReason(important), 'importance');
    assert.equal(memoryGateReason(mentioned), 'mentions');
    assert.equal(memoryGateReason(lowImportance), null);
    assert.equal(isTrainableMemory(lowStrength), false);

    const trainable = ledger.trainableMemories().map((memory) => memory.id);
    assert.deepEqual(new Set(trainable), new Set([pinned.id, important.id, mentioned.id]));
    assert.ok(!trainable.includes(lowImportance.id));
    assert.ok(!trainable.includes(lowStrength.id));
    assert.ok(!trainable.includes(pending.id));
    assert.ok(!trainable.includes(archived.id));
    assert.equal(ENTRY_STRENGTH, 0.6);
  });
});

test('reinforce bumps mentions/strength, resets consolidated and skips archived', () => {
  withLedger(({ ledger }) => {
    const now = Date.parse('2026-06-01T00:00:00.000Z');
    const memory = ledger.createMemory({
      summary: '用户养猫', status: 'internalized', importance: 4, strength: 1.0,
      mentions: 1, consolidated: true,
    });
    const reinforced = ledger.reinforceMemory(memory.id, { now });
    assert.equal(reinforced.mentions, 2);
    assert.equal(reinforced.strength, 1.5);
    assert.equal(reinforced.lastUsedAt, new Date(now).toISOString());
    assert.equal(reinforced.consolidated, false);

    ledger.updateMemory(memory.id, { strength: 4.8 });
    const capped = ledger.reinforceMemory(memory.id, { now: now + 1 });
    assert.equal(capped.strength, MAX_STRENGTH);
    assert.equal(capped.mentions, 3);

    const archived = ledger.createMemory({ summary: '已归档', status: 'internalized' });
    ledger.updateMemory(archived.id, { status: 'archived' });
    assert.equal(ledger.reinforceMemory(archived.id), null);
    assert.equal(ledger.getMemory(archived.id).status, 'archived');
  });
});

test('consolidate creates a higher-level memory and archives its sources', () => {
  withLedger(({ ledger }) => {
    const now = Date.parse('2026-06-01T00:00:00.000Z');
    const a = ledger.createMemory({
      summary: '用户养了一只叫橘子的猫', status: 'internalized', importance: 4, entities: ['橘子'],
    });
    const b = ledger.createMemory({
      summary: '用户每天给猫铲屎', status: 'internalized', importance: 3, entities: ['猫'],
    });
    const c = ledger.createMemory({ summary: '无关记忆', status: 'internalized' });

    const merged = ledger.consolidateMemories({
      summary: '用户长期养猫（橘子），有固定照料习惯',
      detail: '由多条零碎记忆抽象而来',
      category: '偏好与习惯',
      importance: 5,
      entities: ['橘子', '宠物'],
      queries: ['我养宠物吗', '我的猫叫什么', '我的日常习惯'],
      sourceIds: [a.id, b.id],
    }, { now });
    assert.ok(merged.id);
    assert.equal(merged.summary, '用户长期养猫（橘子），有固定照料习惯');
    assert.equal(merged.importance, 5);
    assert.deepEqual(merged.entities, ['橘子', '宠物']);
    assert.deepEqual(merged.sourceIds, [a.id, b.id]);
    assert.equal(merged.consolidated, false);
    assert.equal(merged.status, 'internalized');

    const sourceA = ledger.getMemory(a.id);
    const sourceB = ledger.getMemory(b.id);
    assert.equal(sourceA.status, 'archived');
    assert.equal(sourceA.storedStatus, 'archived');
    assert.equal(sourceB.storedStatus, 'archived');
    assert.equal(sourceA.summary, '用户养了一只叫橘子的猫', 'source content is retained');
    assert.ok(sourceA.history.some((entry) => entry.includes(merged.id)));
    assert.equal(ledger.getMemory(c.id).status, 'internalized');

    const trainable = ledger.trainableMemories().map((memory) => memory.id);
    assert.ok(!trainable.includes(a.id));
    assert.ok(!trainable.includes(b.id));
    assert.ok(trainable.includes(merged.id));

    assert.equal(ledger.consolidateMemories({ summary: 'x', sourceIds: ['missing'] }), null);
    assert.equal(ledger.consolidateMemories({ summary: 'x', sourceIds: [] }), null);
  });
});

test('digest merge supports all five v2 actions end to end', () => {
  withLedger(({ ledger }) => {
    const now = Date.parse('2026-06-01T00:00:00.000Z');
    const existing = ledger.createMemory({
      summary: '用户住北京', status: 'internalized', importance: 4, entities: ['城市'],
    });
    const oldA = ledger.createMemory({
      summary: '用户喝咖啡', status: 'internalized', importance: 3,
    });
    const oldB = ledger.createMemory({
      summary: '用户早上喝美式', status: 'internalized', importance: 3,
    });
    const stale = ledger.createMemory({ summary: '用户用旧手机', status: 'internalized' });

    const items = normalizeDigestItems({ items: [
      {
        action: 'add', summary: '用户养猫', importance: 5, entities: ['橘子', '宠物'],
        queries: ['我养猫吗', '猫叫什么', '宠物名字'], category: '人物与关系',
      },
      { action: 'update', id: existing.id, summary: '以前住北京 → 现在住上海', importance: 4, queries: ['我住哪'] },
      { action: 'reinforce', id: existing.id },
      {
        action: 'consolidate', summary: '用户有固定的早晨咖啡习惯',
        source_ids: [oldA.id, oldB.id], importance: 4, entities: ['咖啡'], queries: ['我爱喝什么'],
      },
      { action: 'discard', id: stale.id },
    ] });
    assert.deepEqual(items.map((item) => item.action), ['add', 'update', 'reinforce', 'consolidate', 'discard']);

    const result = mergeDigest(ledger, { items }, { writeMode: 'auto', now });
    assert.equal(result.added.length, 1);
    assert.equal(result.updated.length, 1);
    assert.equal(result.reinforced.length, 1);
    assert.equal(result.consolidated.length, 1);
    assert.equal(result.discarded.length, 1);

    const added = result.added[0];
    assert.equal(added.importance, 5);
    assert.deepEqual(added.entities, ['橘子', '宠物']);
    assert.deepEqual(added.queries, ['我养猫吗', '猫叫什么', '宠物名字']);

    const updated = ledger.getMemory(existing.id);
    assert.equal(updated.summary, '以前住北京 → 现在住上海');
    assert.ok(updated.history.includes('用户住北京'), 'update keeps the old summary');
    assert.equal(updated.mentions, 2, 'reinforce increments mentions');
    assert.equal(updated.strength, 1.5);
    assert.equal(updated.importance, 4);
    assert.deepEqual(updated.entities, ['城市']);

    const consolidated = result.consolidated[0];
    assert.equal(consolidated.status, 'internalized');
    assert.deepEqual(consolidated.sourceIds, [oldA.id, oldB.id]);
    assert.equal(ledger.getMemory(oldA.id).storedStatus, 'archived');
    assert.equal(ledger.getMemory(oldB.id).storedStatus, 'archived');
    assert.equal(ledger.getMemory(stale.id), null);
  });
});

test('update without importance keeps the existing importance', () => {
  withLedger(({ ledger }) => {
    const memory = ledger.createMemory({
      summary: '核心事实', status: 'internalized', importance: 5, entities: ['身份'],
    });
    const result = mergeDigest(ledger, { items: [
      { action: 'update', id: memory.id, summary: '核心事实（更新）' },
    ] });
    assert.equal(result.updated[0].importance, 5);
    assert.deepEqual(result.updated[0].entities, ['身份']);
  });
});

test('replay selection: pinned + top-K by strength, deduplicated', () => {
  const memories = [];
  for (let i = 0; i < 15; i += 1) {
    memories.push({
      id: `m${String(i).padStart(2, '0')}`, pinned: false, strength: i + 1, mentions: 1,
    });
  }
  memories.push({ id: 'pinned-low', pinned: true, strength: 0.5, mentions: 1 });
  memories.push({ id: 'pinned-high', pinned: true, strength: 20, mentions: 1 });
  // Pinned is always included even when far outside top-K.
  const picked = selectReplayMemories(memories, 3);
  // Top 3 by strength include pinned-high (20), m14 (15) and m13 (14);
  // pinned-low is added even though it is far outside the top-K.
  assert.deepEqual(new Set(picked.map((m) => m.id)), new Set(['pinned-low', 'pinned-high', 'm14', 'm13']));
  assert.equal(picked.length, 4);

  // Default K=10.
  const defaultPicked = selectReplayMemories(memories);
  assert.equal(DEFAULT_REPLAY_K, 10);
  // Top 10 includes pinned-high; pinned-low is the extra 11th entry.
  assert.equal(defaultPicked.length, 11);
  const low = memories.filter((m) => !m.pinned).sort((a, b) => b.strength - a.strength);
  // pinned-high occupies one of the 10 replay slots, so only the top 9
  // non-pinned memories fit.
  for (const memory of low.slice(0, 9)) {
    assert.ok(defaultPicked.some((pickedMemory) => pickedMemory.id === memory.id));
  }
  assert.ok(!defaultPicked.some((m) => m.id === low[9].id));

  // A pinned memory inside the top-K is not duplicated.
  const overlap = selectReplayMemories([
    { id: 'p', pinned: true, strength: 10, mentions: 1 },
    { id: 'a', pinned: false, strength: 9, mentions: 1 },
  ], 2);
  assert.deepEqual(overlap.map((m) => m.id), ['p', 'a']);
});

test('buildJob trains fresh trainable memories plus replayed consolidated ones', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-replay-'));
  const stateDir = path.join(dir, 'state');
  fs.mkdirSync(stateDir, { recursive: true });
  const config = defaultConfig();
  config.stateDir = stateDir;
  config.repoDir = path.join(dir, 'repo');
  const db = openDatabase(path.join(stateDir, 'moemem.db'));
  const ledger = new Ledger(db);
  try {
    const fresh = ledger.createMemory({
      summary: '新记忆', status: 'internalized', importance: 4, strength: 1.0,
    });
    const pinned = ledger.createMemory({
      summary: '固定核心', status: 'internalized', pinned: true, consolidated: true,
    });
    const consolidated = [];
    for (let i = 0; i < 12; i += 1) {
      const memory = ledger.createMemory({
        summary: `老记忆 ${i}`, status: 'internalized', importance: 3, strength: 0.7 + i * 0.1,
        consolidated: true,
      });
      consolidated.push(memory);
    }
    // Below the gate: never sent, even though it is internalized.
    const gated = ledger.createMemory({
      summary: '海马体暂存', status: 'internalized', importance: 2, strength: 1.0, mentions: 1,
    });

    const job = buildJob(config, ledger, { jobId: 'job_replay', mode: 'train' });
    const ids = job.train.memories.map((memory) => memory.id);
    assert.equal(new Set(ids).size, ids.length, 'no duplicate memories');
    assert.ok(ids.includes(fresh.id));
    assert.ok(ids.includes(pinned.id));
    assert.ok(!ids.includes(gated.id));
    assert.equal(job.train.replay_k, 10);
    // 10 replay entries (pinned is one of them) + 1 fresh memory.
    assert.equal(job.train.memories.length, 1 + 10);

    const freshEntry = job.train.memories.find((memory) => memory.id === fresh.id);
    assert.equal(freshEntry.replay, false);
    assert.equal(freshEntry.sample_weight, 1.0);
    const pinnedEntry = job.train.memories.find((memory) => memory.id === pinned.id);
    assert.equal(pinnedEntry.replay, true);
    assert.equal(pinnedEntry.sample_weight, 1.5);
    assert.equal(pinnedEntry.pinned, true);

    // Replay picks the highest-strength consolidated memories.
    const replayIds = job.train.memories.filter((memory) => memory.replay).map((memory) => memory.id);
    // Top 10 by strength: pinned + the nine strongest consolidated memories.
    const expectedReplay = new Set([
      pinned.id,
      ...consolidated.slice(3).map((memory) => memory.id),
    ]);
    assert.deepEqual(new Set(replayIds), expectedReplay);

    // replayK is configurable.
    config.replayK = 3;
    const small = buildJob(config, ledger, { jobId: 'job_replay2', mode: 'train' });
    assert.equal(small.train.replay_k, 3);
    // Top 3 = pinned + the two strongest consolidated memories.
    assert.equal(small.train.memories.filter((memory) => memory.replay).length, 3);
  } finally {
    closeDatabase(db);
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('client UI exposes sleep phase copy, consolidation badges and strength bar', () => {
  const source = fs.readFileSync(new URL('../src/client.js', import.meta.url), 'utf8');
  let definition = null;
  const fakeWindow = { __ModuleLoader__: { load(def) { definition = def; } } };
  new Function('window', source)(fakeWindow);
  assert.ok(definition, 'client module registered');
  const reactStub = {
    createElement: () => null,
    useState: () => [],
    useEffect: () => {},
    useCallback: (fn) => fn,
    useRef: () => ({ current: null }),
  };
  const plugin = definition.factory((name) => (name === 'react' ? reactStub : {}));
  const zh = plugin.__dicts.zh;
  const en = plugin.__dicts.en;
  assert.equal(zh['state.sleeping'], '睡眠整理记忆中...');
  assert.equal(en['state.sleeping'], 'Sleep consolidating...');
  assert.equal(zh['phase.digest'], '消化');
  assert.equal(zh['phase.capture'], '采集');
  assert.equal(zh['phase.train'], '训练');
  assert.equal(zh['phase.restart'], '唤醒');
  assert.equal(zh['ledger.consolidated'], '已入脑');
  assert.equal(zh['ledger.hippocampus'], '海马体暂存');
  assert.ok(zh['ledger.mentions'].includes('×'));
  assert.ok(zh['ledger.strength'].includes('强度'));
  assert.equal(zh['ledger.status.archived'], '已归档');
  assert.equal(en['ledger.consolidated'], 'Consolidated');
  assert.equal(en['ledger.hippocampus'], 'Hippocampus buffer');

  // The client maps job.phase and renders the strength bar / badges.
  for (const needle of [
    'sleepLabel(t, status)', 'SLEEP_PHASE_KEYS', 'job.phase',
    'moemem-strength-bar', 'moemem-status-consolidated', 'moemem-status-hippocampus',
    "t('ledger.mentions'", "t('ledger.consolidated')", "t('ledger.hippocampus')",
  ]) {
    assert.ok(source.includes(needle), `client source should include ${needle}`);
  }
});

test('panel API returns v2 fields, status sleep phase and validates replayK', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-api-v2-'));
  const config = defaultConfig();
  config.stateDir = path.join(dir, 'state');
  config.repoDir = dir;
  config.enabled = false;
  const runtime = new MoememRuntime({
    config,
    logger: { info() {}, warn() {}, error() {} },
    timers: false,
  });
  try {
    const created = await routeApi(runtime, {
      method: 'POST',
      pathname: '/api/moemem/memories',
      body: {
        summary: '用户养了一只叫橘子的猫',
        detail: '宠物',
        category: '人物与关系',
        status: 'internalized',
        importance: 5,
        entities: ['橘子', '宠物'],
        strength: 2.5,
        mentions: 3,
        consolidated: true,
        queries: ['猫叫什么', '我养宠物吗', '宠物名字'],
      },
    });
    assert.equal(created.status, 200);
    const item = created.body.item;
    assert.equal(item.importance, 5);
    assert.deepEqual(item.entities, ['橘子', '宠物']);
    assert.equal(item.strength, 2.5);
    assert.equal(item.mentions, 3);
    assert.equal(item.consolidated, true);

    const listed = await routeApi(runtime, { method: 'GET', pathname: '/api/moemem/ledger' });
    assert.equal(listed.body.items[0].importance, 5);
    assert.deepEqual(listed.body.items[0].entities, ['橘子', '宠物']);
    assert.equal(listed.body.items[0].consolidated, true);
    assert.equal(typeof listed.body.items[0].strength, 'number');
    assert.equal(typeof listed.body.items[0].mentions, 'number');

    const updated = await routeApi(runtime, {
      method: 'POST',
      pathname: '/api/moemem/memories',
      body: { id: item.id, strength: 4.0, mentions: 4, consolidated: false },
    });
    assert.equal(updated.status, 200);
    assert.equal(updated.body.item.strength, 4.0);
    assert.equal(updated.body.item.mentions, 4);
    assert.equal(updated.body.item.consolidated, false);

    const status = await routeApi(runtime, { method: 'GET', pathname: '/api/moemem/status' });
    assert.equal(status.status, 200);
    assert.equal(status.body.sleeping, false);
    assert.equal(status.body.sleepPhase, null);
    assert.equal(status.body.ledger.consolidated, 0);
    assert.equal(status.body.ledger.archived, 0);
    assert.ok('job' in status.body && 'phase' in status.body.job);

    const good = validateConfig({ ...defaultConfig(), replayK: 5 });
    assert.equal(good.ok, true);
    assert.equal(good.config.replayK, 5);
    assert.equal(validateConfig({ ...defaultConfig(), replayK: -1 }).ok, false);
    assert.equal(validateConfig({ ...defaultConfig(), replayK: 1.5 }).ok, false);
  } finally {
    runtime.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('runtime: reinforce-only digest still trains and marks the memory consolidated', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-rt-v2-'));
  fs.mkdirSync(path.join(dir, 'trainer'), { recursive: true });
  const trainerPython = writeFakeTrainer(dir, {
    items: [{ action: 'reinforce', id: 'm_existing' }],
  });
  const config = defaultConfig();
  config.stateDir = path.join(dir, 'state');
  config.repoDir = dir;
  config.trainerPython = trainerPython;
  config.apiBase = 'http://127.0.0.1:1';
  config.engine = { apiBase: 'http://127.0.0.1:1', timeoutMs: 100 };
  config.frequency = { idleMinutes: 1440, scheduled: 'off', scheduledTime: '03:00' };
  config.backup = { enabled: false, dir: '', keep: 10, daily: false };
  config.autoReload = false;
  config.writeMode = 'auto';
  const runtime = new MoememRuntime({
    config,
    logger: { info() {}, warn() {}, error() {} },
    timers: false,
  });
  try {
    assert.deepEqual(runtime.configErrors, []);
    assert.equal(runtime.config.trainerPython, trainerPython);
    assert.equal(fs.existsSync(trainerPython), true);
    const created = runtime.ledger.createMemory({
      id: 'm_existing',
      summary: '老大喜欢猫',
      status: 'internalized',
      importance: 4,
      strength: 1.0,
      consolidated: true,
      version: 'v1',
      queries: ['猫', '宠物', '喜欢什么'],
    });
    runtime.ledger.addTurn({ role: 'user', content: '我又想起猫了' });
    const result = await runtime.startConsolidation('manual');
    await waitIdle(runtime);
    assert.equal(result.ok, true, JSON.stringify(result));
    assert.equal(result.digest.reinforced, 1);
    assert.ok(result.train && result.train.ok);
    const memory = runtime.ledger.getMemory(created.id);
    assert.equal(memory.mentions, 2);
    assert.equal(memory.strength, 1.5);
    assert.equal(memory.consolidated, true);
    assert.equal(memory.storedStatus, 'internalized');
    assert.equal(memory.version, 'v1');
    assert.equal(runtime.ledger.listSnapshots().length, 1);
    const eventTypes = runtime.ledger.listEvents(50).map((event) => event.type);
    assert.ok(eventTypes.includes('train_done'));
  } finally {
    runtime.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
