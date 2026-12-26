import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { parseMoememControl, sanitizeUpstreamHeaders } from '../src/control.js';
import { shouldCaptureTurn, prepareCapturedTurn, refineAgentText } from '../src/capture.js';
import { createGatewayServer } from '../src/server.js';
import { SseCollector } from '../src/proxy.js';
import { MOEMEM_FORMAT } from '../src/core/safetensors.js';

function makeTempDir(prefix = 'moemem-gw-test-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

/** Build a minimal valid moemem-1 safetensors binary buffer for testing. */
function buildFakeMoememSafetensors({ layers = '20-35', rank = 64, hidden = 16, version = 'v0' } = {}) {
  const data = Buffer.alloc(16, 0);
  const header = {
    'layers.20.gate_b': { dtype: 'F32', shape: [4], data_offsets: [0, 16] },
    __metadata__: {
      format: MOEMEM_FORMAT,
      version,
      layers,
      rank: String(rank),
      hidden: String(hidden),
      base_model: 'test-model',
      created: '2026-12-26T00:00:00Z',
    },
  };
  const headerBytes = Buffer.from(JSON.stringify(header), 'utf8');
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(headerBytes.length), 0);
  return Buffer.concat([prefix, headerBytes, data]);
}

function startMockUpstream(handler) {
  return new Promise((resolve) => {
    const srv = http.createServer(handler);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      resolve({
        server: srv,
        url: `http://127.0.0.1:${port}`,
        close: () => new Promise((r) => srv.close(() => r())),
      });
    });
  });
}

test('control.js: body overrides headers, strips body.moemem and X-MoEMem-* headers, validates fields', () => {
  const body = {
    model: 'qwen4',
    messages: [{ role: 'user', content: 'hi' }],
    moemem: {
      use_memory: false,
      record: false,
      recall_mode: 'weight_only',
      session_id: 'sess-body',
      persona_id: 'catgirl',
      emotion_scale: 0.75,
    },
  };
  const headers = {
    'x-moemem-use-memory': 'true',
    'x-moemem-record': 'true',
    'x-moemem-recall-mode': 'hybrid',
    'x-moemem-session-id': 'sess-hdr',
    authorization: 'Bearer keep-me',
  };
  const { control, forwardBody } = parseMoememControl(body, headers);
  assert.equal(control.use_memory, false);
  assert.equal(control.record, false);
  assert.equal(control.explicit_record, false);
  assert.equal(control.recall_mode, 'weight_only');
  assert.equal(control.session_id, 'sess-body');
  assert.equal(control.persona_id, 'catgirl');
  assert.equal(control.emotion_scale, 0.75);
  assert.equal(control.is_internal_trainer, true);
  assert.equal('moemem' in forwardBody, false);

  const cleanHeaders = sanitizeUpstreamHeaders(headers, { upstreamHost: '127.0.0.1:8081', bodyLength: 42 });
  assert.equal(cleanHeaders['x-moemem-use-memory'], undefined);
  assert.equal(cleanHeaders['x-moemem-record'], undefined);
  assert.equal(cleanHeaders.authorization, 'Bearer keep-me');

  // recall_mode=off forces use_memory=false even if header said true
  const offParsed = parseMoememControl({ messages: [] }, { 'x-moemem-recall-mode': 'off', 'x-moemem-use-memory': 'true' });
  assert.equal(offParsed.control.use_memory, false);
  assert.equal(offParsed.control.recall_mode, 'off');

  // invalid recall_mode & emotion_scale throw 400 ApiError
  assert.throws(() => parseMoememControl({ moemem: { recall_mode: 'bogus' } }), { status: 400 });
  assert.throws(() => parseMoememControl({ moemem: { emotion_scale: 1.5 } }), { status: 400 });
  assert.throws(() => parseMoememControl({ moemem: { use_memory: 'yes' } }), { status: 400 });
});

test('capture.js: three capture policies (all / chat_only / opt_in) and refineAgentTurns', () => {
  assert.equal(shouldCaptureTurn({ capturePolicy: 'all', userText: 'hello', assistantText: 'world' }), true);
  assert.equal(shouldCaptureTurn({ capturePolicy: 'all', explicitRecord: false, userText: 'hello', assistantText: 'world' }), false);
  assert.equal(shouldCaptureTurn({ capturePolicy: 'opt_in', explicitRecord: undefined, userText: 'hello', assistantText: 'world' }), false);
  assert.equal(shouldCaptureTurn({ capturePolicy: 'opt_in', explicitRecord: true, userText: 'hello', assistantText: 'world' }), true);

  const bigCode = '```js\n' + Array.from({ length: 30 }, (_, i) => `const line_${i} = ${i} * 2; // padding text here`).join('\n') + '\n```';
  assert.equal(shouldCaptureTurn({ capturePolicy: 'chat_only', userText: bigCode, assistantText: bigCode, hasTools: true }), false);
  assert.equal(shouldCaptureTurn({ capturePolicy: 'chat_only', userText: '我喜欢喝美式咖啡', assistantText: '记住啦！' }), true);

  const agentReply = `我帮老大改好了端口配置：\n${bigCode}\n<tool_call>${'x'.repeat(300)}</tool_call>\n最终结论：网关监听 127.0.0.1:8082。`;
  const refined = refineAgentText(agentReply);
  assert.match(refined, /\[omitted js code block/);
  assert.match(refined, /\[omitted tool payload\]/);
  assert.match(refined, /最终结论：网关监听 127\.0\.0\.1:8082/);

  const unrefined = prepareCapturedTurn({ userText: 'hi', assistantText: agentReply, refineAgentTurns: false });
  assert.ok(unrefined.assistantText.includes('const line_0'));
});

test('SseCollector accumulates delta chunks incrementally', () => {
  const col = new SseCollector();
  col.push(Buffer.from('data: {"choices":[{"delta":{"content":"你好，"}}]}\n\n'));
  col.push(Buffer.from('data: {"choices":[{"delta":{"content":"老大！"}}]}\n\ndata: [DONE]\n\n'));
  col.end();
  assert.equal(col.text(), '你好，老大！');
  assert.equal(col.done, true);
});

test('proxy: zero-TTFT SSE passthrough, strips body.moemem, captures when record=true and skips when record=false', async () => {
  const dir = makeTempDir();
  const receivedUpstreams = [];
  const upstream = await startMockUpstream((req, res) => {
    if (req.url === '/v1/memory/status') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ enabled: true, version: 'v1', layers: '20-35', rank: 64, per_request_toggle: true }));
      return;
    }
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      receivedUpstreams.push({ body: parsed, headers: req.headers });
      res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8' });
      res.write('data: {"choices":[{"delta":{"content":"第一段"}}]}\n\n');
      setTimeout(() => {
        res.write('data: {"choices":[{"delta":{"content":"第二段"}}]}\n\ndata: [DONE]\n\n');
        res.end();
      }, 120);
    });
  });

  const gw = createGatewayServer({
    host: '127.0.0.1',
    port: 0,
    upstream: upstream.url,
    dataDir: dir,
    timers: false,
    autoInitBootstrap: false,
    autoDefaultExpert: true,
  });
  const started = await gw.start();
  try {
    // 1. Streaming request with record=true: measure first-chunk arrival before 120ms second chunk.
    const t0 = Date.now();
    const resp = await fetch(`${started.url}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-moemem-session-id': 's-stream' },
      body: JSON.stringify({
        model: 'qwen4',
        stream: true,
        messages: [{ role: 'user', content: '我养了一只橘猫叫阿橘' }],
        moemem: { use_memory: true, record: true, recall_mode: 'hybrid' },
      }),
    });
    assert.equal(resp.status, 200);
    const reader = resp.body.getReader();
    const first = await reader.read();
    const firstChunkMs = Date.now() - t0;
    assert.ok(firstChunkMs < 95, `expected zero-TTFT first chunk before 120ms second chunk, got ${firstChunkMs}ms`);
    let fullSse = Buffer.from(first.value).toString('utf8');
    while (true) {
      const next = await reader.read();
      if (next.done) break;
      fullSse += Buffer.from(next.value).toString('utf8');
    }
    assert.ok(fullSse.includes('第一段') && fullSse.includes('第二段'));
    // Wait briefly for setImmediate async capture
    await new Promise((r) => setTimeout(r, 30));

    // Verify body.moemem and x-moemem-* headers were stripped before hitting upstream
    assert.equal(receivedUpstreams.length, 1);
    assert.equal('moemem' in receivedUpstreams[0].body, false);
    assert.equal(receivedUpstreams[0].body.moemem_use_memory, true);
    assert.equal(receivedUpstreams[0].headers['x-moemem-session-id'], undefined);

    const turnsAfter1 = gw.runtime.ledger.uncapturedTurns(20);
    assert.equal(turnsAfter1.length, 2);
    assert.equal(turnsAfter1[0].role, 'user');
    assert.equal(turnsAfter1[0].content, '我养了一只橘猫叫阿橘');
    assert.equal(turnsAfter1[1].role, 'assistant');
    assert.equal(turnsAfter1[1].content, '第一段第二段');

    // 2. Incognito request (record: false, use_memory: false): pending_turns MUST NOT grow!
    const resp2 = await fetch(`${started.url}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model: 'qwen4',
        stream: true,
        messages: [{ role: 'user', content: '这是秘密无痕消息' }],
        moemem: { use_memory: false, record: false },
      }),
    });
    assert.equal(resp2.status, 200);
    await resp2.text();
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(gw.runtime.ledger.uncapturedTurns(20).length, 2);
    assert.equal(receivedUpstreams[1].body.moemem_use_memory, false);
    assert.equal(receivedUpstreams[1].body.moemem_context, false);

    // 3. Status API accurately exposes perRequestToggle from upstream
    const statusRes = await fetch(`${started.url}/api/moemem/status`).then((r) => r.json());
    assert.equal(statusRes.perRequestToggle, true);
  } finally {
    await gw.stop();
    await upstream.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('sleepPolicy: reject returns strict HTTP 503 with custom message, queue waits or 503-timeouts, wake interrupts', async () => {
  const dir = makeTempDir();
  const upstream = await startMockUpstream((req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ id: 'chatcmpl-1', choices: [{ message: { role: 'assistant', content: '醒啦！' } }] }));
  });
  const gw = createGatewayServer({
    host: '127.0.0.1',
    port: 0,
    upstream: upstream.url,
    dataDir: dir,
    timers: false,
    autoInitBootstrap: false,
    autoDefaultExpert: true,
    config: {
      sleepPolicy: 'reject',
      sleepRejectMessage: '自定义睡眠拒绝：正在做梦整理记忆，请稍后再试',
      sleepQueueTimeoutMs: 1000,
    },
  });
  const started = await gw.start();
  try {
    // Simulate active sleep
    gw.runtime.pipelineActive = true;

    // 1. reject -> MUST be HTTP 503 OpenAI error JSON (never 200 assistant message!)
    const rej = await fetch(`${started.url}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'qwen4', messages: [{ role: 'user', content: 'hi' }] }),
    });
    assert.equal(rej.status, 503);
    assert.equal(rej.headers.get('retry-after'), '30');
    const rejJson = await rej.json();
    assert.equal(rejJson.error.code, 'moemem_sleeping');
    assert.equal(rejJson.error.message, '自定义睡眠拒绝：正在做梦整理记忆，请稍后再试');
    assert.equal('choices' in rejJson, false);

    // 2. queue -> waits for sleep end and succeeds (200)
    gw.runtime.updateConfig({ sleepPolicy: 'queue', sleepQueueTimeoutMs: 2000 });
    setTimeout(() => {
      gw.runtime.pipelineActive = false;
      gw.runtime._notifySleepEnded();
    }, 80);
    const qRes = await fetch(`${started.url}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'qwen4', messages: [{ role: 'user', content: 'queued msg' }] }),
    });
    assert.equal(qRes.status, 200);
    const qJson = await qRes.json();
    assert.equal(qJson.choices[0].message.content, '醒啦！');

    // 3. queue timeout -> returns HTTP 503
    gw.runtime.pipelineActive = true;
    gw.runtime.config.sleepQueueTimeoutMs = 60;
    const qtRes = await fetch(`${started.url}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'qwen4', messages: [{ role: 'user', content: 'timeout msg' }] }),
    });
    assert.equal(qtRes.status, 503);
    const qtJson = await qtRes.json();
    assert.equal(qtJson.error.code, 'moemem_sleep_queue_timeout');

    // 4. wake -> wakes up and forwards normally (200)
    gw.runtime.updateConfig({ sleepPolicy: 'wake', sleepQueueTimeoutMs: 2000 });
    gw.runtime.pipelineActive = true;
    const wRes = await fetch(`${started.url}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'qwen4', messages: [{ role: 'user', content: 'wake up!' }] }),
    });
    assert.equal(wRes.status, 200);
    assert.equal(gw.runtime.isSleeping(), false);
  } finally {
    await gw.stop();
    await upstream.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('dashboard stats API, bootstrap v0 auto-init, reset-bootstrap, WebUI static serving & Bearer token auth', async () => {
  const dir = makeTempDir();
  const prebuiltPath = path.join(dir, 'prebuilt_bootstrap.safetensors');
  fs.writeFileSync(prebuiltPath, buildFakeMoememSafetensors({ layers: '20-35', rank: 64, version: 'v0' }));

  const gw = createGatewayServer({
    host: '127.0.0.1',
    port: 0,
    upstream: 'http://127.0.0.1:19999',
    dataDir: dir,
    timers: false,
    autoDefaultExpert: true,
    authToken: 'secret-token-123',
    config: {
      bootstrapAssetPath: prebuiltPath,
    },
  });
  const started = await gw.start();
  try {
    // Auto-init copied matching bootstrap prior v0!
    assert.equal(fs.existsSync(path.join(dir, 'memory.safetensors')), true);
    assert.equal(gw.runtime.ledger.getSnapshot('v0', { withLedger: false })?.reason, 'bootstrap_prior');

    // Auth token enforced on /api/moemem/*
    const unauth = await fetch(`${started.url}/api/moemem/stats`);
    assert.equal(unauth.status, 401);

    // Seed today memories & sleep events directly in ledger (avoid spawning real trainer during unit test)
    const m1 = gw.runtime.ledger.createMemory({ summary: '老大喜欢猫娘风格', status: 'internalized', importance: 4, mentions: 3, strength: 2.2, consolidated: false });
    gw.runtime.ledger.createMemory({ summary: '已入脑旧记忆', status: 'internalized', importance: 5, consolidated: true });
    gw.runtime.ledger.addEvent('sleep_finished', { startedAt: '2026-12-26T01:00:00Z', finishedAt: '2026-12-26T01:01:00Z', durationMs: 60000, version: 'v1', ok: true });
    gw.runtime.ledger.addEvent('sleep_finished', { startedAt: '2026-12-26T02:00:00Z', finishedAt: '2026-12-26T02:02:00Z', durationMs: 120000, version: 'v2', ok: true });

    const stats = await fetch(`${started.url}/api/moemem/stats`, {
      headers: { authorization: 'Bearer secret-token-123' },
    }).then((r) => r.json());
    assert.equal(stats.ok, true);
    assert.equal(stats.todayCollectedCount, 2);
    assert.equal(stats.lastSleep.durationMs, 120000);
    assert.equal(stats.avgSleepDurationMs, 90000);
    assert.equal(stats.pendingBrainCount, 1);
    assert.equal(stats.pendingBrainItems[0].id, m1.id);
    assert.equal(stats.pendingBrainItems[0].entryGatePass, true);

    // Reset to bootstrap v0 clears personal memories while preserving v0 weights
    const resetRes = await fetch(`${started.url}/api/moemem/actions/reset-bootstrap`, {
      method: 'POST',
      headers: { authorization: 'Bearer secret-token-123', 'content-type': 'application/json' },
      body: JSON.stringify({}),
    }).then((r) => r.json());
    assert.equal(resetRes.ok, true);
    assert.equal(resetRes.version, 'v0');
    assert.equal(resetRes.memoriesCleared, 2);
    assert.equal(gw.runtime.ledger.listMemories().length, 0);
    assert.equal(fs.existsSync(path.join(dir, 'memory.safetensors')), true);

    // Standalone WebUI served without DSH __ModuleLoader__
    const html = await fetch(`${started.url}/ui`).then((r) => r.text());
    assert.match(html, /MoEMem v4\.\d/);
    const appJs = await fetch(`${started.url}/ui/app.js`).then((r) => r.text());
    assert.equal(appJs.includes('__ModuleLoader__'), false);
    assert.match(appJs, /pending-brain-drawer/);
    assert.match(appJs, /refineAgentTurns/);
    assert.match(appJs, /cf-rank/);

    // Bootstrap rank validation + custom rank persistence
    const badRank = await fetch(`${started.url}/api/moemem/actions/bootstrap`, {
      method: 'POST',
      headers: { authorization: 'Bearer secret-token-123', 'content-type': 'application/json' },
      body: JSON.stringify({ rank: 99999 }),
    });
    assert.equal(badRank.status, 400);

    const bootstrap512 = path.join(dir, 'prebuilt_512.safetensors');
    fs.writeFileSync(bootstrap512, buildFakeMoememSafetensors({ layers: '20-35', rank: 512, version: 'v0' }));
    gw.runtime.updateConfig({ bootstrapAssetPath: bootstrap512 });
    const bootRes = await fetch(`${started.url}/api/moemem/actions/bootstrap`, {
      method: 'POST',
      headers: { authorization: 'Bearer secret-token-123', 'content-type': 'application/json' },
      body: JSON.stringify({ rank: 512 }),
    }).then((r) => r.json());
    assert.equal(bootRes.ok, true);
    assert.equal(bootRes.rank, 512);
    assert.equal(bootRes.rankChanged, true);
    assert.equal(gw.runtime.config.engine.memoryRank, 512);

    // Healthz and offline perRequestToggle fallback check
    const hz = await fetch(`${started.url}/healthz`).then((r) => r.json());
    assert.equal(hz.ok, true);
    const st = await fetch(`${started.url}/api/moemem/status`, {
      headers: { authorization: 'Bearer secret-token-123' },
    }).then((r) => r.json());
    assert.equal(st.perRequestToggle, false);
    assert.equal(st.bootstrap.rank, 512);
  } finally {
    await gw.stop();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
