/**
 * Ultra-thin DSH host plugin for MoEMem v4.0 (zero SQLite, zero scheduler).
 * Stores transient per-session toggle state in memory and injects `body.moemem`
 * + `X-MoEMem-*` headers into outgoing OpenAI requests targeting the MoEMem gateway.
 */
import {
  DEFAULT_GATEWAY_URL,
  defaultToggleState,
  normalizeToggleState,
  buildMoememHeaders,
  injectMoememIntoBody,
  isGatewayChatRequest,
} from './shared.js';

export const name = 'dsh-moemem-toggle';
export const inject = { webServer: { required: false } };

/** Pure in-memory toggle state store (per-session with global default). */
export class ToggleStateStore {
  constructor(initial = {}) {
    this.defaultState = normalizeToggleState(initial);
    this.sessions = new Map();
    this.activeSessionId = null;
  }

  get(sessionId = null) {
    const sid = sessionId || this.activeSessionId;
    if (sid && this.sessions.has(String(sid))) {
      return { ...this.sessions.get(String(sid)) };
    }
    return { ...this.defaultState };
  }

  set(patch, sessionId = null) {
    const current = this.get(sessionId);
    const next = normalizeToggleState({ ...current, ...(patch || {}) });
    if (sessionId) {
      const sid = String(sessionId);
      this.sessions.set(sid, next);
      this.activeSessionId = sid;
    } else {
      this.defaultState = next;
    }
    return { ...next };
  }
}

/**
 * Wrap a `fetch` implementation so POST requests to `<gatewayUrl>/v1/chat/completions`
 * automatically carry the active `moemem` control block and `X-MoEMem-*` headers.
 */
export function createGatewayFetchWrapper(baseFetch, store, { gatewayUrl = DEFAULT_GATEWAY_URL } = {}) {
  return function moememToggleFetch(input, init = undefined) {
    const url = typeof input === 'string' ? input : (input instanceof URL ? input.href : input?.url);
    const method = String(init?.method || (typeof input === 'object' && input?.method) || 'GET').toUpperCase();
    if (method !== 'POST' || !isGatewayChatRequest(url, gatewayUrl)) {
      return baseFetch(input, init);
    }
    const sessionId = store.activeSessionId || null;
    const state = store.get(sessionId);
    const moememHeaders = buildMoememHeaders(state, sessionId);
    const nextInit = { ...(init || {}) };

    // Merge X-MoEMem-* headers cleanly (supporting Headers, array, or plain object).
    const mergedHeaders = new Headers(nextInit.headers || (typeof input === 'object' ? input?.headers : undefined));
    for (const [k, v] of Object.entries(moememHeaders)) {
      if (!mergedHeaders.has(k)) mergedHeaders.set(k, v);
    }
    nextInit.headers = mergedHeaders;

    // Inject `body.moemem` when body is a JSON string.
    if (typeof nextInit.body === 'string' && nextInit.body.trim().startsWith('{')) {
      try {
        const parsed = JSON.parse(nextInit.body);
        nextInit.body = JSON.stringify(injectMoememIntoBody(parsed, state, sessionId));
      } catch {
        // Non-JSON body: headers still carry the control flags.
      }
    }
    return baseFetch(input, nextInit);
  };
}

function readSmallJson(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > 64 * 1024) { reject(new Error('payload too large')); return; }
      chunks.push(chunk);
    });
    req.on('end', () => {
      const text = Buffer.concat(chunks).toString('utf8').trim();
      if (!text) { resolve({}); return; }
      try { resolve(JSON.parse(text)); } catch { reject(new Error('invalid json')); }
    });
    req.on('error', reject);
  });
}

function sendJson(res, status, body) {
  const text = JSON.stringify(body);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'content-length': Buffer.byteLength(text),
  });
  res.end(text);
}

export function apply(ctx, config = {}) {
  const gatewayUrl = String(config?.gatewayUrl || process.env.MOEMEM_GATEWAY_URL || DEFAULT_GATEWAY_URL).replace(/\/+$/, '');
  const store = new ToggleStateStore(defaultToggleState());
  const logger = ctx?.logger ?? console;

  // Track active session id from lightweight DSH events without storing any message content.
  if (typeof ctx?.on === 'function') {
    ctx.on('session/event', (session) => {
      const sid = session?.id ?? session?.sessionId;
      if (sid) store.activeSessionId = String(sid);
    });
  }

  // Install reversible fetch hook targeting only `<gatewayUrl>/v1/chat/completions`.
  const originalFetch = globalThis.fetch;
  if (typeof originalFetch === 'function' && typeof ctx?.effect === 'function') {
    ctx.effect(() => {
      const wrapped = createGatewayFetchWrapper(originalFetch, store, { gatewayUrl });
      globalThis.fetch = wrapped;
      return () => {
        if (globalThis.fetch === wrapped) globalThis.fetch = originalFetch;
      };
    }, 'moemem-toggle: fetch hook');
  }

  // Expose minimal state sync API for the composer popover (zero DB, memory only).
  if (ctx?.webServer && typeof ctx.webServer.register === 'function') {
    ctx.effect(() => ctx.webServer.register({
      kind: 'prefix',
      path: '/api/moemem-toggle',
      auth: 'required',
      handler: async (req, res) => {
        const method = String(req.method || 'GET').toUpperCase();
        const url = new URL(req.url || '/', 'http://127.0.0.1');
        const sessionId = url.searchParams.get('sessionId') || null;
        if (method === 'GET') {
          sendJson(res, 200, { ok: true, gatewayUrl, state: store.get(sessionId) });
          return;
        }
        if (method === 'POST') {
          try {
            const body = await readSmallJson(req);
            const next = store.set(body, body?.sessionId || sessionId);
            sendJson(res, 200, { ok: true, gatewayUrl, state: next });
          } catch (error) {
            sendJson(res, 400, { ok: false, error: error.message });
          }
          return;
        }
        sendJson(res, 405, { ok: false, error: 'method not allowed' });
      },
    }), 'moemem-toggle: state api');
  }

  logger?.info?.(`[dsh-moemem-toggle] loaded (gateway=${gatewayUrl})`);
  return { store, gatewayUrl };
}

export default { name, inject, apply };
