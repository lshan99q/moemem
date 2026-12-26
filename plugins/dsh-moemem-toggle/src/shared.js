/**
 * Pure request-control builders for dsh-moemem-toggle (zero I/O, zero SQLite).
 */

export const DEFAULT_GATEWAY_URL = 'http://127.0.0.1:8082';
export const TOGGLE_RECALL_MODES = Object.freeze(['gateway', 'weight_only', 'hybrid', 'context_fallback', 'off']);

export function defaultToggleState() {
  return {
    useMemory: true,
    incognito: false,
    recallMode: 'gateway',
  };
}

export function normalizeToggleState(input) {
  const base = defaultToggleState();
  if (!input || typeof input !== 'object' || Array.isArray(input)) return base;
  const useMemory = typeof input.useMemory === 'boolean' ? input.useMemory : base.useMemory;
  const incognito = typeof input.incognito === 'boolean' ? input.incognito : base.incognito;
  const recallMode = typeof input.recallMode === 'string' && TOGGLE_RECALL_MODES.includes(input.recallMode)
    ? input.recallMode
    : base.recallMode;
  return { useMemory, incognito, recallMode };
}

/** Build the `body.moemem` control object matching V4_GATEWAY_REFACTOR_SPEC §2.1. */
export function buildMoememControl(rawState, sessionId = null) {
  const st = normalizeToggleState(rawState);
  const effectiveUseMemory = st.recallMode === 'off' ? false : st.useMemory;
  const ctrl = {
    use_memory: effectiveUseMemory,
    record: !st.incognito,
  };
  if (st.recallMode !== 'gateway') {
    ctrl.recall_mode = st.recallMode;
  }
  if (typeof sessionId === 'string' && sessionId.trim()) {
    ctrl.session_id = sessionId.trim();
  }
  return ctrl;
}

/** Build `X-MoEMem-*` HTTP headers matching V4_GATEWAY_REFACTOR_SPEC §2.1. */
export function buildMoememHeaders(rawState, sessionId = null) {
  const ctrl = buildMoememControl(rawState, sessionId);
  const headers = {
    'X-MoEMem-Use-Memory': String(ctrl.use_memory),
    'X-MoEMem-Record': String(ctrl.record),
  };
  if (ctrl.recall_mode) headers['X-MoEMem-Recall-Mode'] = ctrl.recall_mode;
  if (ctrl.session_id) headers['X-MoEMem-Session-Id'] = ctrl.session_id;
  return headers;
}

/** Inject `moemem` control block into an OpenAI chat completions JSON body without mutating input. */
export function injectMoememIntoBody(body, rawState, sessionId = null) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return body;
  const existing = body.moemem && typeof body.moemem === 'object' && !Array.isArray(body.moemem) ? body.moemem : {};
  const computed = buildMoememControl(rawState, sessionId);
  return {
    ...body,
    moemem: {
      ...computed,
      ...existing,
    },
  };
}

/** True when `requestUrl` points to the configured MoEMem gateway `/v1/chat/completions`. */
export function isGatewayChatRequest(requestUrl, gatewayUrl = DEFAULT_GATEWAY_URL) {
  if (!requestUrl) return false;
  try {
    const req = new URL(String(requestUrl));
    const gw = new URL(String(gatewayUrl || DEFAULT_GATEWAY_URL));
    if (req.origin !== gw.origin) return false;
    const cleanPath = req.pathname.replace(/\/+$/, '');
    return cleanPath === '/v1/chat/completions';
  } catch {
    return false;
  }
}
