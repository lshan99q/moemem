/**
 * Strata engine HTTP helpers: status, health, reload (CONTRACT.md §4.3).
 * Every call is bounded by a short timeout and degrades gracefully offline.
 */
import { ApiError } from './errors.js';

function authHeaders(config) {
  const headers = { 'content-type': 'application/json' };
  if (config && typeof config.apiKey === 'string' && config.apiKey) headers.authorization = `Bearer ${config.apiKey}`;
  return headers;
}

function baseUrl(config) {
  return String(config?.apiBase || 'http://127.0.0.1:8081').replace(/\/+$/, '');
}

async function requestJson(url, options, timeoutMs, fetchImpl) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(url, { ...options, signal: controller.signal });
    const text = await response.text();
    let json = null;
    try { json = text ? JSON.parse(text) : null; } catch { /* not json */ }
    return { status: response.status, ok: response.ok, json, text };
  } finally {
    clearTimeout(timer);
  }
}

/**
 * GET /v1/memory/status. Never throws; returns an offline shape on failure.
 * @returns {Promise<{ok:boolean, reachable:boolean, enabled:boolean, version:any, layers:any, bytes:any, capture:any, error?:string}>}
 */
export async function fetchEngineStatus(config, { timeoutMs = 1500, fetchImpl = globalThis.fetch } = {}) {
  const offline = {
    ok: false, reachable: false, enabled: false, version: null, layers: null,
    rank: null, hidden: null, bytes: null, capture: null, perRequestToggle: false, reqEnabled: null,
  };
  try {
    const response = await requestJson(`${baseUrl(config)}/v1/memory/status`, { method: 'GET', headers: authHeaders(config) }, timeoutMs, fetchImpl);
    if (response.status === 404) {
      return { ...offline, reachable: true, error: 'engine does not expose /v1/memory/status (memory patch not deployed or not enabled)' };
    }
    if (!response.ok) {
      return { ...offline, reachable: true, error: `engine status HTTP ${response.status}` };
    }
    const body = response.json && typeof response.json === 'object' ? response.json : {};
    const enabled = body.enabled === undefined ? Boolean(body.ok) : Boolean(body.enabled);
    return {
      ok: enabled,
      reachable: true,
      enabled,
      version: body.version ?? null,
      layers: body.layers ?? null,
      rank: body.rank ?? null,
      hidden: body.hidden ?? null,
      bytes: body.bytes ?? null,
      capture: body.capture ?? null,
      perRequestToggle: Boolean(body.per_request_toggle),
      reqEnabled: body.req_enabled === undefined ? null : Boolean(body.req_enabled),
    };
  } catch (error) {
    const reason = error?.name === 'AbortError' ? 'timeout' : (error?.message || 'unreachable');
    return { ...offline, error: reason };
  }
}

/** GET /health. Never throws. */
export async function checkEngineHealth(config, { timeoutMs = 1500, fetchImpl = globalThis.fetch } = {}) {
  try {
    const response = await requestJson(`${baseUrl(config)}/health`, { method: 'GET', headers: authHeaders(config) }, timeoutMs, fetchImpl);
    return { ok: response.ok, status: response.status, reachable: true };
  } catch (error) {
    return { ok: false, status: null, reachable: false, error: error?.name === 'AbortError' ? 'timeout' : (error?.message || 'unreachable') };
  }
}

/**
 * POST /v1/memory/reload. Throws ApiError(502) when the engine refuses.
 * @returns {Promise<{ok:true, path:string|null, response:any}>}
 */
export async function reloadEngine(config, { path: memoryPath = null, timeoutMs = 15000, fetchImpl = globalThis.fetch } = {}) {
  const payload = memoryPath ? { path: memoryPath } : {};
  let response;
  try {
    response = await requestJson(`${baseUrl(config)}/v1/memory/reload`, {
      method: 'POST', headers: authHeaders(config), body: JSON.stringify(payload),
    }, timeoutMs, fetchImpl);
  } catch (error) {
    const reason = error?.name === 'AbortError' ? 'timeout' : (error?.message || 'unreachable');
    throw new ApiError(502, `engine reload failed: ${reason}`);
  }
  if (!response.ok) {
    throw new ApiError(502, `engine reload failed: HTTP ${response.status}`);
  }
  return { ok: true, path: memoryPath, response: response.json };
}
