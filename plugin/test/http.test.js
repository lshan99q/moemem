import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { EventEmitter } from 'node:events';
import { MoememRuntime } from '../src/runtime.js';
import { routeApi, createHttpAdapter, isSameOrigin, isOwnerPeer, API_PREFIX } from '../src/http.js';
import { writeFakeTrainer, makeSafetensors, waitIdle } from './helpers.js';

function makeRuntime(tmp, extra = {}) {
  fs.mkdirSync(path.join(tmp, 'trainer'), { recursive: true });
  const trainer = writeFakeTrainer(tmp);
  return new MoememRuntime({
    config: {
      stateDir: path.join(tmp, 'state'),
      repoDir: tmp,
      trainerPython: trainer,
      apiBase: 'http://127.0.0.1:1',
      engine: { apiBase: 'http://127.0.0.1:1', timeoutMs: 150 },
      frequency: { idleMinutes: 15, scheduled: 'off', scheduledTime: '03:00' },
      backup: { enabled: false, dir: '', keep: 10, daily: false },
      ...extra,
    },
    logger: { info() {}, warn() {}, error() {} },
  });
}

function mockRes() {
  return {
    statusCode: 0,
    headers: {},
    chunks: [],
    headersSent: false,
    writeHead(status, headers) {
      this.statusCode = status;
      this.headers = { ...headers };
      this.headersSent = true;
      return this;
    },
    setHeader(key, value) {
      this.headers[key.toLowerCase()] = value;
    },
    end(data) {
      if (data) this.chunks.push(Buffer.isBuffer(data) ? data : Buffer.from(String(data)));
      this.body = Buffer.concat(this.chunks);
      this.finished = true;
    },
  };
}

function mockReq({ method = 'GET', url = '/', headers = {}, body = null }) {
  const req = new EventEmitter();
  req.method = method;
  req.url = url;
  req.headers = { ...headers };
  const chunks = [];
  if (body !== null && body !== undefined) {
    chunks.push(Buffer.isBuffer(body) ? body : Buffer.from(typeof body === 'string' ? body : JSON.stringify(body)));
  }
  process.nextTick(() => {
    for (const chunk of chunks) req.emit('data', chunk);
    req.emit('end');
  });
  return req;
}

async function callAdapter(adapter, options) {
  const req = mockReq(options);
  const res = mockRes();
  await adapter(req, res, options.peer);
  let body = null;
  if (res.body && res.body.length) {
    try { body = JSON.parse(res.body.toString('utf8')); } catch { body = res.body.toString('utf8'); }
  }
  return { status: res.statusCode, headers: res.headers, body, res };
}

const OWNER = { principal: { kind: 'owner' } };
const GUEST = { principal: { kind: 'guest' } };

test('isOwnerPeer and isSameOrigin helpers', () => {
  assert.equal(isOwnerPeer(OWNER), true);
  assert.equal(isOwnerPeer(GUEST), false);
  assert.equal(isOwnerPeer(undefined), false);
  assert.equal(isSameOrigin({}), true);
  assert.equal(isSameOrigin({ origin: 'http://localhost:8899', host: 'localhost:8899' }), true);
  assert.equal(isSameOrigin({ origin: 'http://evil.example', host: 'localhost:8899' }), false);
  assert.equal(isSameOrigin({ origin: 'http://evil.example' }, ['http://evil.example']), true);
  assert.equal(isSameOrigin({ origin: 'not a url' }), false);
});

test('createHttpAdapter: auth, origin, methods and content-type', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-http-'));
  const runtime = makeRuntime(tmp);
  const adapter = createHttpAdapter(runtime, { bodyLimit: 256 });
  try {
    let r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/status`, headers: { host: 'localhost:8899' }, peer: GUEST });
    assert.equal(r.status, 403);
    assert.equal(r.body.ok, false);

    r = await callAdapter(adapter, {
      method: 'GET', url: `${API_PREFIX}/status`,
      headers: { host: 'localhost:8899', origin: 'http://evil.example' }, peer: OWNER,
    });
    assert.equal(r.status, 403);
    assert.match(r.body.error, /cross-origin/);

    r = await callAdapter(adapter, {
      method: 'GET', url: `${API_PREFIX}/status`,
      headers: { host: 'localhost:8899', origin: 'http://localhost:8899' }, peer: OWNER,
    });
    assert.equal(r.status, 200);
    assert.equal(r.body.ok, true);
    assert.equal(r.body.state, 'ready');

    r = await callAdapter(adapter, { method: 'PUT', url: `${API_PREFIX}/status`, peer: OWNER });
    assert.equal(r.status, 405);

    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories`,
      headers: { 'content-type': 'text/plain', 'content-length': '2' },
      body: '{}', peer: OWNER,
    });
    assert.equal(r.status, 415);

    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories`,
      headers: { 'content-type': 'application/json', 'content-length': '5' },
      body: '{oops', peer: OWNER,
    });
    assert.equal(r.status, 400);
    assert.match(r.body.error, /invalid JSON/);

    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories`,
      headers: { 'content-type': 'application/json' },
      body: { summary: 'x'.repeat(1000) }, peer: OWNER,
    });
    assert.equal(r.status, 413);
    assert.match(r.body.error, /too large/);

    r = await callAdapter(adapter, { method: 'GET', url: '/api/other', peer: OWNER });
    assert.equal(r.status, 404);
  } finally {
    runtime.dispose();
  }
});

test('HTTP API: memories CRUD, pin, confirm, reject, events', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-http-'));
  const runtime = makeRuntime(tmp, { autoReload: false, writeMode: 'confirm' });
  const adapter = createHttpAdapter(runtime);
  const jsonHeaders = { 'content-type': 'application/json', host: 'localhost:8899' };
  try {
    // Empty onboarding state
    let r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/ledger`, peer: OWNER });
    assert.equal(r.status, 200);
    assert.deepEqual(r.body.items, []);

    // Validation error
    r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/memories`, headers: jsonHeaders, body: {}, peer: OWNER });
    assert.equal(r.status, 400);

    // Create
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories`, headers: jsonHeaders,
      body: { summary: '老大喜欢猫', detail: '叫年糕', category: '偏好与习惯', queries: ['猫'] }, peer: OWNER,
    });
    assert.equal(r.status, 200);
    const created = r.body.item;
    assert.equal(created.status, 'internalized');
    assert.equal(created.category, '偏好与习惯');

    // Create pending
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories`, headers: jsonHeaders,
      body: { summary: '老大的手机号 13800000000', sensitive: true, status: 'pending' }, peer: OWNER,
    });
    assert.equal(r.status, 200);
    const pending = r.body.item;
    assert.equal(pending.status, 'pending');

    // List + search + filter
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/ledger?q=猫`, peer: OWNER });
    assert.equal(r.body.items.length, 1);
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/ledger?category=${encodeURIComponent('待消化队列')}`, peer: OWNER });
    assert.equal(r.body.items.length, 1);

    // Edit (PUT-style POST /memories with id)
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories`, headers: jsonHeaders,
      body: { id: created.id, summary: '老大很喜欢猫', pinned: true }, peer: OWNER,
    });
    assert.equal(r.status, 200);
    assert.equal(r.body.item.summary, '老大很喜欢猫');
    assert.equal(r.body.item.pinned, true);

    // Pin/unpin
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories/${created.id}/pin`, headers: jsonHeaders,
      body: { pinned: false }, peer: OWNER,
    });
    assert.equal(r.status, 200);
    assert.equal(r.body.item.pinned, false);

    // Confirm pending (autoReload=false → no job started)
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories/${pending.id}/confirm`, headers: jsonHeaders, body: {}, peer: OWNER,
    });
    assert.equal(r.status, 200);
    assert.equal(r.body.item.status, 'internalized');
    assert.ok(r.body.item.confirmations >= 1);

    // Reject another pending
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories`, headers: jsonHeaders,
      body: { summary: '临时记忆', status: 'pending' }, peer: OWNER,
    });
    const temp = r.body.item;
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/memories/${temp.id}/reject`, headers: jsonHeaders, body: {}, peer: OWNER,
    });
    assert.equal(r.status, 200);
    assert.equal(r.body.id, temp.id);

    // 404s
    r = await callAdapter(adapter, { method: 'DELETE', url: `${API_PREFIX}/memories/nope`, peer: OWNER });
    assert.equal(r.status, 404);

    // Forget
    r = await callAdapter(adapter, { method: 'DELETE', url: `${API_PREFIX}/memories/${created.id}`, peer: OWNER });
    assert.equal(r.status, 200);

    // Events recorded
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/events?limit=20`, peer: OWNER });
    assert.equal(r.status, 200);
    const types = r.body.items.map((event) => event.type);
    assert.ok(types.includes('memory_added'));
    assert.ok(types.includes('memory_updated'));
    assert.ok(types.includes('memory_rejected'));
    assert.ok(types.includes('memory_forgotten'));
    await waitIdle(runtime, 8000);
  } finally {
    runtime.dispose();
  }
});

test('HTTP API: actions, config, backup, snapshots export/import/download/rollback', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-http-'));
  const runtime = makeRuntime(tmp, { autoReload: false, writeMode: 'auto' });
  const adapter = createHttpAdapter(runtime);
  const jsonHeaders = { 'content-type': 'application/json', host: 'localhost:8899' };
  try {
    // Consolidate without pending turns → 400
    let r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/actions/consolidate`, headers: jsonHeaders, body: {}, peer: OWNER });
    assert.equal(r.status, 400);
    assert.match(r.body.error, /no pending turns/);

    // Cancel with no job
    r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/actions/cancel`, headers: jsonHeaders, body: {}, peer: OWNER });
    assert.equal(r.status, 200);
    assert.equal(r.body.cancelled, false);

    // Pause / resume
    r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/actions/pause`, headers: jsonHeaders, body: { paused: true }, peer: OWNER });
    assert.equal(r.status, 200);
    assert.equal(r.body.paused, true);
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/status`, peer: OWNER });
    assert.equal(r.body.state, 'paused');
    r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/actions/pause`, headers: jsonHeaders, body: { paused: false }, peer: OWNER });
    assert.equal(r.body.paused, false);

    // Incognito (session scoped and global)
    r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/actions/incognito`, headers: jsonHeaders, body: { incognito: true, sessionId: 's1' }, peer: OWNER });
    assert.equal(r.status, 200);
    assert.equal(r.body.incognito, false);
    assert.deepEqual(r.body.incognitoSessions, ['s1']);
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/status`, peer: OWNER });
    assert.deepEqual(r.body.incognitoSessions, ['s1']);
    r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/actions/incognito`, headers: jsonHeaders, body: { incognito: false, sessionId: 's1' }, peer: OWNER });
    assert.deepEqual(r.body.incognitoSessions, []);

    // Config get/post
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/config`, peer: OWNER });
    assert.equal(r.status, 200);
    assert.equal(r.body.config.frequency.idleMinutes, 15);
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/config`, headers: jsonHeaders,
      body: { frequency: { idleMinutes: 30, scheduled: 'daily', scheduledTime: '04:30' }, writeMode: 'mixed' }, peer: OWNER,
    });
    assert.equal(r.status, 200);
    assert.equal(r.body.config.frequency.idleMinutes, 30);
    assert.equal(r.body.config.writeMode, 'mixed');
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/config`, headers: jsonHeaders,
      body: { writeMode: 'bogus' }, peer: OWNER,
    });
    assert.equal(r.status, 400);
    assert.match(r.body.error, /writeMode/);

    // Backup get/post
    const backupDir = path.join(tmp, 'backups');
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/backup`, headers: jsonHeaders,
      body: { dir: backupDir, keep: 3, daily: true }, peer: OWNER,
    });
    assert.equal(r.status, 200);
    assert.equal(r.body.settings.keep, 3);
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/backup`, peer: OWNER });
    assert.equal(r.body.settings.dir, backupDir);

    // Seed a snapshot directly, then export/list/download
    const snapDir = path.join(tmp, 'state', 'snapshots');
    fs.mkdirSync(snapDir, { recursive: true });
    fs.writeFileSync(path.join(snapDir, 'v0.safetensors'), makeSafetensors('v0'));
    const v0Ledger = runtime.ledger.exportLedger('v0');
    fs.writeFileSync(path.join(snapDir, 'v0.json'), JSON.stringify(v0Ledger));
    runtime.ledger.insertSnapshot({ version: 'v0', path: path.join(snapDir, 'v0.safetensors'), bytes: 100, reason: 'test', ledger: v0Ledger });

    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/snapshots`, peer: OWNER });
    assert.equal(r.status, 200);
    assert.equal(r.body.items.length, 1);
    assert.equal(r.body.items[0].version, 'v0');

    r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/snapshots/export`, headers: jsonHeaders, body: { version: 'v0' }, peer: OWNER });
    assert.equal(r.status, 200);
    assert.equal(r.body.ok, true);
    assert.ok(fs.existsSync(r.body.path));

    const dl = await routeApi(runtime, { method: 'GET', pathname: `${API_PREFIX}/snapshots/v0/download` });
    assert.equal(dl.status, 200);
    assert.equal(dl.download.filename, 'v0.safetensors');
    assert.ok(fs.existsSync(dl.download.path));

    // Import from path (safetensors + ledger)
    const importDir = path.join(tmp, 'import');
    fs.mkdirSync(importDir, { recursive: true });
    const importSt = path.join(importDir, 'custom.safetensors');
    fs.writeFileSync(importSt, makeSafetensors('v7'));
    fs.writeFileSync(path.join(importDir, 'custom.ledger.json'), JSON.stringify({
      version: 'v7',
      memories: [{ summary: '导入的初始画像', detail: '来自旧备份', category: '长期背景与项目', status: 'internalized', queries: ['画像'] }],
    }));
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/snapshots/import`, headers: jsonHeaders,
      body: { path: importSt, reload: false }, peer: OWNER,
    });
    assert.equal(r.status, 200);
    assert.equal(r.body.version, 'v1');
    assert.equal(r.body.reloaded, false);
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/ledger`, peer: OWNER });
    assert.equal(r.body.items.length, 1);
    assert.equal(r.body.items[0].summary, '导入的初始画像');

    // Rollback to v0 restores the ledger snapshot
    r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/snapshots/v0/rollback`, headers: jsonHeaders, body: {}, peer: OWNER });
    assert.equal(r.status, 200);
    assert.equal(r.body.version, 'v0');
    r = await callAdapter(adapter, { method: 'GET', url: `${API_PREFIX}/ledger`, peer: OWNER });
    assert.equal(r.body.items.length, 0);

    // Invalid import file
    const badFile = path.join(importDir, 'bad.safetensors');
    fs.writeFileSync(badFile, Buffer.from('not a safetensors file'));
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/snapshots/import`, headers: jsonHeaders,
      body: { path: badFile, reload: false }, peer: OWNER,
    });
    assert.equal(r.status, 400);
    assert.match(r.body.error, /safetensors/i);

    // Missing path
    r = await callAdapter(adapter, {
      method: 'POST', url: `${API_PREFIX}/snapshots/import`, headers: jsonHeaders,
      body: { path: path.join(importDir, 'nope.safetensors') }, peer: OWNER,
    });
    assert.equal(r.status, 404);
    await waitIdle(runtime, 8000);
  } finally {
    runtime.dispose();
  }
});

test('HTTP API: manual consolidate runs fake trainer end-to-end and creates v1', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-http-'));
  const runtime = makeRuntime(tmp, { autoReload: false, writeMode: 'auto' });
  const adapter = createHttpAdapter(runtime);
  const jsonHeaders = { 'content-type': 'application/json', host: 'localhost:8899' };
  try {
    runtime.captureSessionEvent({ id: 'sess-1' }, {
      type: 'user/message', seq: 1, time: Date.now(),
      data: { role: 'user', id: 'u1', content: [{ type: 'text', text: '我喜欢猫' }] },
    });
    runtime.captureSessionEvent({ id: 'sess-1' }, {
      type: 'assistant/message', seq: 2, time: Date.now(),
      data: { turn: 1, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: '记住啦' }] }, stream: false },
    });

    const r = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/actions/consolidate`, headers: jsonHeaders, body: {}, peer: OWNER });
    assert.equal(r.status, 200);
    assert.equal(r.body.started, true);
    await waitIdle(runtime, 8000);

    const status = await routeApi(runtime, { method: 'GET', pathname: `${API_PREFIX}/status` });
    assert.equal(status.body.version, 'v1');
    assert.ok(status.body.ledger.total >= 1);

    const snaps = await routeApi(runtime, { method: 'GET', pathname: `${API_PREFIX}/snapshots` });
    assert.equal(snaps.body.items.length, 1);
    assert.equal(snaps.body.items[0].version, 'v1');

    // Second consolidate with no new turns → 400
    const again = await callAdapter(adapter, { method: 'POST', url: `${API_PREFIX}/actions/consolidate`, headers: jsonHeaders, body: {}, peer: OWNER });
    assert.equal(again.status, 400);
  } finally {
    runtime.dispose();
  }
});
