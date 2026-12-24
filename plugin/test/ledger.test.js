import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { openDatabase, closeDatabase } from '../src/db.js';
import { Ledger } from '../src/ledger.js';
import { mergeDigest, normalizeDigestItems, resolveWriteStatus } from '../src/digest-merge.js';
import { normalizeCategory, CATEGORIES } from '../src/config.js';

function withLedger(fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-ledger-'));
  const db = openDatabase(path.join(dir, 'moemem.db'));
  const ledger = new Ledger(db);
  try {
    return fn({ dir, db, ledger });
  } finally {
    closeDatabase(db);
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test('ledger CRUD: create, get, list, update, pin, confirm, delete', () => {
  withLedger(({ ledger }) => {
    const created = ledger.createMemory({
      summary: '  老大喜欢喝美式  ',
      detail: '不加糖',
      category: '偏好与习惯',
      status: 'internalized',
      queries: ['咖啡', '美式', '咖啡'],
    });
    assert.ok(created.id);
    assert.equal(created.summary, '老大喜欢喝美式');
    assert.equal(created.category, '偏好与习惯');
    assert.equal(created.status, 'internalized');
    assert.deepEqual(created.queries, ['咖啡', '美式']);

    const fetched = ledger.getMemory(created.id);
    assert.equal(fetched.detail, '不加糖');

    assert.equal(ledger.listMemories().length, 1);
    assert.equal(ledger.listMemories({ category: '偏好与习惯' }).length, 1);
    assert.equal(ledger.listMemories({ category: '人物与关系' }).length, 0);
    assert.equal(ledger.listMemories({ status: 'internalized' }).length, 1);
    assert.equal(ledger.listMemories({ status: 'pending' }).length, 0);
    assert.equal(ledger.listMemories({ q: '美式' }).length, 1);
    assert.equal(ledger.listMemories({ q: '不存在' }).length, 0);

    const updated = ledger.updateMemory(created.id, { summary: '老大喜欢喝冰美式', detail: '少冰' });
    assert.equal(updated.summary, '老大喜欢喝冰美式');
    assert.equal(updated.detail, '少冰');
    assert.equal(updated.version, null, 'content change resets version');

    const pinned = ledger.setPinned(created.id, true);
    assert.equal(pinned.pinned, true);
    assert.equal(pinned.status, 'pinned');
    assert.equal(pinned.storedStatus, 'internalized');

    const unpinned = ledger.setPinned(created.id, false);
    assert.equal(unpinned.pinned, false);
    assert.equal(unpinned.status, 'internalized');

    const pending = ledger.createMemory({ summary: '待确认', status: 'pending' });
    const confirmed = ledger.confirmMemory(pending.id);
    assert.equal(confirmed.status, 'internalized');
    assert.equal(ledger.countMemories().pending, 0);

    assert.equal(ledger.deleteMemory(created.id), true);
    assert.equal(ledger.getMemory(created.id), null);
    assert.equal(ledger.deleteMemory(created.id), false);
  });
});

test('ledger rejects empty summary and normalizes unknown category', () => {
  withLedger(({ ledger }) => {
    assert.throws(() => ledger.createMemory({ summary: '   ' }), /summary is required/);
    const mem = ledger.createMemory({ summary: '临时事项', category: '不认识' });
    assert.equal(mem.category, '待消化队列');
    assert.ok(CATEGORIES.includes(mem.category));
  });
});

test('category aliases normalize to canonical categories', () => {
  assert.equal(normalizeCategory('人物与关系'), '人物与关系');
  assert.equal(normalizeCategory('偏好与习惯'), '偏好与习惯');
  assert.equal(normalizeCategory('长期背景与项目'), '长期背景与项目');
  assert.equal(normalizeCategory('待消化队列'), '待消化队列');
  assert.equal(normalizeCategory('待消化'), '待消化队列');
  assert.equal(normalizeCategory(''), '待消化队列');
});

test('digest merge: auto mode internalizes non-sensitive, keeps sensitive pending', () => {
  withLedger(({ ledger }) => {
    const result = mergeDigest(ledger, {
      items: [
        { action: 'add', summary: '老大养了一只猫', detail: '叫年糕', category: '人物与关系', queries: ['猫'] },
        { action: 'add', summary: '老大的手机号是 13800000000', sensitive: true, category: '人物与关系' },
      ],
    }, { writeMode: 'auto' });
    assert.equal(result.items, 2);
    assert.equal(result.added.length, 2);
    assert.equal(result.added[0].status, 'internalized');
    assert.equal(result.added[1].status, 'pending');
    assert.equal(result.pending, 1);
    assert.equal(result.internalized, 1);
    const memories = ledger.listMemories();
    assert.equal(memories.length, 2);
    assert.equal(ledger.listMemories({ status: 'pending' }).length, 1);
    assert.equal(ledger.countMemories().internalized, 1);
    assert.equal(ledger.countMemories().pending, 1);
  });
});

test('digest merge: confirm mode keeps everything pending', () => {
  withLedger(({ ledger }) => {
    const result = mergeDigest(ledger, {
      items: [
        { action: 'add', summary: '项目代号 MoEMem' },
        { action: 'add', summary: '敏感信息', sensitive: true },
      ],
    }, { writeMode: 'confirm' });
    assert.equal(result.added[0].status, 'pending');
    assert.equal(result.added[1].status, 'pending');
    assert.equal(result.internalized, 0);
    assert.equal(result.pending, 2);
  });
});

test('digest merge: mixed mode pending on sensitive or major_change', () => {
  withLedger(({ ledger }) => {
    const result = mergeDigest(ledger, {
      items: [
        { action: 'add', summary: '普通新增', major_change: false },
        { action: 'add', summary: '重大变化', major_change: true },
        { action: 'add', summary: '敏感内容', sensitive: true },
      ],
    }, { writeMode: 'mixed' });
    assert.deepEqual(result.added.map((m) => m.status), ['internalized', 'pending', 'pending']);
  });
});

test('digest merge: update appends old summary to history and merges queries', () => {
  withLedger(({ ledger }) => {
    const existing = ledger.createMemory({
      summary: '旧摘要',
      detail: '旧细节',
      category: '偏好与习惯',
      status: 'internalized',
      queries: ['旧查询'],
    });

    const updateResult = mergeDigest(ledger, {
      items: [{
        action: 'update',
        id: existing.id,
        summary: '新摘要',
        detail: '新细节',
        category: '偏好与习惯',
        queries: ['新查询'],
      }],
    }, { writeMode: 'auto' });
    assert.equal(updateResult.updated.length, 1);
    assert.equal(updateResult.updated[0].status, 'internalized');

    const afterUpdate = ledger.getMemory(existing.id);
    assert.equal(afterUpdate.summary, '新摘要');
    assert.equal(afterUpdate.detail, '新细节');
    assert.deepEqual(afterUpdate.history, ['旧摘要']);
    assert.deepEqual(afterUpdate.queries, ['旧查询', '新查询']);
    assert.equal(afterUpdate.confirmations, 1);
    assert.equal(afterUpdate.status, 'internalized');

    // Second update appends the previous summary, keeping order.
    mergeDigest(ledger, {
      items: [{ action: 'update', id: existing.id, summary: '第三版', detail: '细节3' }],
    }, { writeMode: 'auto' });
    const afterSecond = ledger.getMemory(existing.id);
    assert.deepEqual(afterSecond.history, ['旧摘要', '新摘要']);
    assert.equal(afterSecond.summary, '第三版');
    assert.equal(afterSecond.confirmations, 2);

    const discardResult = mergeDigest(ledger, {
      items: [{ action: 'discard', id: existing.id }],
    }, { writeMode: 'auto' });
    assert.deepEqual(discardResult.discarded, [existing.id]);
    assert.equal(ledger.getMemory(existing.id), null);
    assert.equal(ledger.listMemories().length, 0);
  });
});

test('digest merge: pinned update stays pinned; sensitive update becomes pending', () => {
  withLedger(({ ledger }) => {
    const pinned = ledger.createMemory({ summary: '固定项', status: 'internalized', pinned: true });
    const pending = ledger.createMemory({ summary: '普通项', status: 'internalized' });
    const result = mergeDigest(ledger, {
      items: [
        { action: 'update', id: pinned.id, summary: '固定项 v2' },
        { action: 'update', id: pending.id, summary: '敏感更新', sensitive: true },
      ],
    }, { writeMode: 'auto' });
    assert.equal(result.updated[0].status, 'pinned');
    assert.equal(result.updated[1].status, 'pending');
    assert.equal(result.pending, 1);
  });
});

test('digest merge: missing id and invalid items are skipped', () => {
  withLedger(({ ledger }) => {
    const result = mergeDigest(ledger, {
      items: [
        { action: 'update', id: 'mem_missing', summary: 'x' },
        { action: 'discard', id: 'mem_missing' },
        { action: 'add', summary: '' },
        { action: 'bogus', summary: 'nope' },
        null,
      ],
    }, { writeMode: 'auto' });
    assert.equal(result.added.length, 0);
    assert.equal(result.updated.length, 0);
    assert.equal(result.discarded.length, 0);
    assert.equal(result.skipped.length, 2);
    assert.equal(ledger.listMemories().length, 0);
  });
});

test('normalizeDigestItems and resolveWriteStatus edge cases', () => {
  const items = normalizeDigestItems({
    items: [
      { action: 'add', summary: 'a', detail: 'd', category: '偏好与习惯', queries: 'q1', sensitive: 1, major_change: 0 },
      { action: 'update', id: 'm1', summary: 'b' },
      { action: 'add' },
    ],
  });
  assert.equal(items.length, 2);
  assert.equal(items[0].sensitive, true);
  assert.equal(items[0].majorChange, false);
  assert.deepEqual(items[0].queries, []);
  assert.equal(items[1].action, 'update');

  assert.equal(resolveWriteStatus('auto', { sensitive: false }), 'internalized');
  assert.equal(resolveWriteStatus('auto', { sensitive: true }), 'pending');
  assert.equal(resolveWriteStatus('confirm', { sensitive: false }), 'pending');
  assert.equal(resolveWriteStatus('mixed', { sensitive: false, majorChange: false }), 'internalized');
  assert.equal(resolveWriteStatus('mixed', { majorChange: true }), 'pending');
  assert.equal(resolveWriteStatus('unknown-mode', {}), 'internalized');
});

test('pending turns: add, list, uncaptured, mark captured, prune', () => {
  withLedger(({ ledger }) => {
    assert.equal(ledger.countUncapturedTurns(), 0);
    ledger.addTurn({ sessionId: 's1', role: 'user', content: 'hello' });
    ledger.addTurn({ sessionId: 's1', role: 'assistant', content: 'hi' });
    ledger.addTurn({ sessionId: 's1', role: 'user', content: '   ' });
    assert.equal(ledger.countUncapturedTurns(), 2);
    assert.equal(ledger.uncapturedTurns(10).length, 2);
    assert.equal(ledger.listTurns({ limit: 10 }).length, 2);
    assert.equal(ledger.listTurns({ captured: false, limit: 10 }).length, 2);
    ledger.markTurnsCapturedByIds(ledger.uncapturedTurns(10).map((t) => t.id), 'job1');
    assert.equal(ledger.countUncapturedTurns(), 0);
    assert.equal(ledger.listTurns({ captured: true, limit: 10 }).length, 2);
    for (let i = 0; i < 10; i += 1) ledger.addTurn({ role: 'user', content: `turn ${i}` });
    // Only captured turns are pruned (limit floor is 10); 2 captured go away, 10 uncaptured stay.
    ledger.pruneTurns(10);
    assert.equal(ledger.listTurns({ limit: 100 }).length, 10);
    assert.equal(ledger.listTurns({ captured: true, limit: 100 }).length, 0);
  });
});

test('snapshots/version numbering, settings, events', () => {
  withLedger(({ ledger }) => {
    assert.equal(ledger.nextVersion(), 'v1');
    const snap = ledger.insertSnapshot({ version: 'v1', path: '/tmp/v1.safetensors', bytes: 10, metrics: { loss: 0.5 } });
    assert.equal(snap.version, 'v1');
    assert.equal(ledger.nextVersion(), 'v2');
    assert.equal(ledger.listSnapshots().length, 1);
    assert.equal(ledger.listSnapshots()[0].version, 'v1');
    assert.equal(ledger.getSnapshot('v1').bytes, 10);
    assert.equal(ledger.maxVersion(), 1);

    ledger.setSetting('writeMode', 'confirm');
    assert.equal(ledger.getSetting('writeMode', 'auto'), 'confirm');
    assert.equal(ledger.getSetting('missing', 'fallback'), 'fallback');
    ledger.setSetting('paused', true);
    assert.equal(ledger.getSetting('paused', false), true);

    const eventId = ledger.addEvent('train_complete', { version: 'v1' });
    assert.equal(typeof eventId, 'number');
    assert.equal(ledger.listEvents(10).length, 1);
    assert.equal(ledger.listEvents(10)[0].type, 'train_complete');
  });
});
