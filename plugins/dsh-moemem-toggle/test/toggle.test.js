import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  defaultToggleState,
  normalizeToggleState,
  buildMoememControl,
  buildMoememHeaders,
  injectMoememIntoBody,
  isGatewayChatRequest,
} from '../src/shared.js';
import plugin, { ToggleStateStore, createGatewayFetchWrapper } from '../src/index.js';

const PLUGIN_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

test('shared helpers: buildMoememControl, headers, body injection and URL matching', () => {
  assert.deepEqual(defaultToggleState(), { useMemory: true, incognito: false, recallMode: 'gateway' });
  assert.deepEqual(normalizeToggleState({ useMemory: false, incognito: true, recallMode: 'invalid' }), {
    useMemory: false, incognito: true, recallMode: 'gateway',
  });

  const ctrlOff = buildMoememControl({ useMemory: true, incognito: true, recallMode: 'off' }, 'sess-1');
  assert.deepEqual(ctrlOff, { use_memory: false, record: false, recall_mode: 'off', session_id: 'sess-1' });

  const hdrs = buildMoememHeaders({ useMemory: false, incognito: true, recallMode: 'weight_only' }, 'sess-2');
  assert.equal(hdrs['X-MoEMem-Use-Memory'], 'false');
  assert.equal(hdrs['X-MoEMem-Record'], 'false');
  assert.equal(hdrs['X-MoEMem-Recall-Mode'], 'weight_only');
  assert.equal(hdrs['X-MoEMem-Session-Id'], 'sess-2');

  const origBody = { model: 'qwen4', messages: [{ role: 'user', content: 'hi' }] };
  const injected = injectMoememIntoBody(origBody, { useMemory: false, incognito: true, recallMode: 'gateway' }, 'sess-3');
  assert.equal('moemem' in origBody, false);
  assert.deepEqual(injected.moemem, { use_memory: false, record: false, session_id: 'sess-3' });

  assert.equal(isGatewayChatRequest('http://127.0.0.1:8083/v1/chat/completions', 'http://127.0.0.1:8083'), true);
  assert.equal(isGatewayChatRequest('http://127.0.0.1:8083/v1/chat/completions'), true);
  assert.equal(isGatewayChatRequest('http://127.0.0.1:8082/v1/chat/completions', 'http://127.0.0.1:8083'), false);
  assert.equal(isGatewayChatRequest('http://127.0.0.1:8083/v1/models', 'http://127.0.0.1:8083'), false);
  assert.equal(isGatewayChatRequest('https://api.openai.com/v1/chat/completions', 'http://127.0.0.1:8083'), false);
});

test('createGatewayFetchWrapper injects body.moemem and headers only on gateway chat requests', async () => {
  const store = new ToggleStateStore();
  store.set({ useMemory: false, incognito: true, recallMode: 'off' }, 'sess-abc');
  const calls = [];
  const fakeFetch = async (input, init) => {
    calls.push({ input, init });
    return { ok: true };
  };
  const wrapped = createGatewayFetchWrapper(fakeFetch, store, { gatewayUrl: 'http://127.0.0.1:8083' });

  await wrapped('http://127.0.0.1:8083/v1/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'qwen4', messages: [{ role: 'user', content: 'test' }] }),
  });
  const sentBody = JSON.parse(calls[0].init.body);
  assert.deepEqual(sentBody.moemem, { use_memory: false, record: false, recall_mode: 'off', session_id: 'sess-abc' });
  assert.equal(calls[0].init.headers.get('x-moemem-use-memory'), 'false');
  assert.equal(calls[0].init.headers.get('x-moemem-record'), 'false');

  // Other hosts pass untouched
  await wrapped('https://example.com/v1/chat/completions', { method: 'POST', body: '{"hello":1}' });
  assert.equal(calls[1].init.body, '{"hello":1}');
});

test('dsh-moemem-toggle plugin has zero SQLite/scheduler and cleans up fetch hook on dispose', () => {
  const srcFiles = ['src/index.js', 'src/shared.js', 'src/client.js'].map((f) => fs.readFileSync(path.join(PLUGIN_DIR, f), 'utf8')).join('\n');
  assert.equal(srcFiles.includes('node:sqlite'), false);
  assert.equal(srcFiles.includes('DatabaseSync'), false);
  assert.match(srcFiles, /http:\/\/127\.0\.0\.1:8083\/ui/);

  const cleanups = [];
  const origFetch = globalThis.fetch;
  const fakeCtx = {
    logger: { info() {}, warn() {} },
    on() {},
    effect(fn) { cleanups.push(fn()); },
    webServer: { register() { return () => {}; } },
  };
  plugin.apply(fakeCtx, { gatewayUrl: 'http://127.0.0.1:8083' });
  assert.notEqual(globalThis.fetch, origFetch);
  for (const fn of cleanups) { if (typeof fn === 'function') fn(); }
  assert.equal(globalThis.fetch, origFetch);
});
