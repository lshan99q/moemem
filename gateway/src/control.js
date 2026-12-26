/**
 * Request-level MoEMem control protocol parser (V4_GATEWAY_REFACTOR_SPEC §2).
 * Supports JSON body `body.moemem.*` and HTTP headers `X-MoEMem-*` (Body wins).
 * Always strips `body.moemem` and `x-moemem-*` before forwarding upstream.
 */
import crypto from 'node:crypto';
import { ApiError } from './core/errors.js';

export const CONTROL_RECALL_MODES = Object.freeze(['weight_only', 'hybrid', 'context_fallback', 'off']);

const MOEMEM_HEADER_PREFIX = 'x-moemem-';

function getHeader(headers, name) {
  if (!headers || typeof headers !== 'object') return undefined;
  const target = name.toLowerCase();
  for (const [k, v] of Object.entries(headers)) {
    if (k.toLowerCase() === target) {
      if (Array.isArray(v)) return v[0];
      return v;
    }
  }
  return undefined;
}

function parseBooleanField(raw, fieldName, { fromHeader = false } = {}) {
  if (raw === undefined || raw === null || raw === '') return undefined;
  if (typeof raw === 'boolean') return raw;
  if (fromHeader && typeof raw === 'string') {
    const norm = raw.trim().toLowerCase();
    if (norm === 'true' || norm === '1' || norm === 'yes' || norm === 'on') return true;
    if (norm === 'false' || norm === '0' || norm === 'no' || norm === 'off') return false;
  }
  throw new ApiError(400, `invalid moemem.${fieldName}: must be a boolean`);
}

function parseRecallMode(raw) {
  if (raw === undefined || raw === null || raw === '') return undefined;
  if (typeof raw !== 'string') {
    throw new ApiError(400, `invalid moemem.recall_mode: must be one of ${CONTROL_RECALL_MODES.join(', ')}`);
  }
  const norm = raw.trim();
  if (!CONTROL_RECALL_MODES.includes(norm)) {
    throw new ApiError(400, `invalid moemem.recall_mode "${norm}": must be one of ${CONTROL_RECALL_MODES.join(', ')}`);
  }
  return norm;
}

function parseStringField(raw, fieldName, maxLen = 256) {
  if (raw === undefined || raw === null) return undefined;
  if (typeof raw !== 'string') throw new ApiError(400, `invalid moemem.${fieldName}: must be a string`);
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  if (trimmed.length > maxLen) throw new ApiError(400, `invalid moemem.${fieldName}: exceeds ${maxLen} characters`);
  return trimmed;
}

function parseEmotionScale(raw, { fromHeader = false } = {}) {
  if (raw === undefined || raw === null || raw === '') return undefined;
  const num = fromHeader && typeof raw === 'string' ? Number(raw.trim()) : raw;
  if (typeof num !== 'number' || !Number.isFinite(num) || num < 0 || num > 1) {
    throw new ApiError(400, 'invalid moemem.emotion_scale: must be a number between 0 and 1');
  }
  return num;
}

/**
 * Parse control fields from request body & headers and return:
 * - `control`: normalized control object
 * - `forwardBody`: shallow-cloned body with `moemem` stripped
 */
export function parseMoememControl(body, headers = {}, options = {}) {
  const defaultRecallMode = CONTROL_RECALL_MODES.includes(options.defaultRecallMode)
    ? options.defaultRecallMode
    : 'context_fallback';

  const isObj = body !== null && typeof body === 'object' && !Array.isArray(body);
  const rawMoemem = isObj ? body.moemem : undefined;
  if (rawMoemem !== undefined && (rawMoemem === null || typeof rawMoemem !== 'object' || Array.isArray(rawMoemem))) {
    throw new ApiError(400, 'invalid moemem: must be a JSON object');
  }
  const b = rawMoemem || {};

  // Body overrides Header.
  const useMemoryBody = parseBooleanField(b.use_memory, 'use_memory', { fromHeader: false });
  const useMemoryHdr = parseBooleanField(getHeader(headers, 'x-moemem-use-memory'), 'use_memory', { fromHeader: true });
  const recallModeBody = parseRecallMode(b.recall_mode);
  const recallModeHdr = parseRecallMode(getHeader(headers, 'x-moemem-recall-mode'));
  const recallMode = recallModeBody ?? recallModeHdr ?? defaultRecallMode;

  let useMemory = useMemoryBody ?? useMemoryHdr ?? true;
  if (recallMode === 'off') useMemory = false;

  const recordBody = parseBooleanField(b.record, 'record', { fromHeader: false });
  const recordHdr = parseBooleanField(getHeader(headers, 'x-moemem-record'), 'record', { fromHeader: true });
  const explicitRecord = recordBody !== undefined ? recordBody : recordHdr;
  const record = explicitRecord !== undefined ? explicitRecord : true;

  const sessionIdBody = parseStringField(b.session_id, 'session_id');
  const sessionIdHdr = parseStringField(getHeader(headers, 'x-moemem-session-id'), 'session_id');
  const bodyUser = isObj && typeof body.user === 'string' && body.user.trim() ? body.user.trim().slice(0, 256) : undefined;
  const sessionId = sessionIdBody ?? sessionIdHdr ?? bodyUser ?? `gw-${crypto.randomBytes(6).toString('hex')}`;

  const personaBody = parseStringField(b.persona_id, 'persona_id', 128);
  const personaHdr = parseStringField(getHeader(headers, 'x-moemem-persona'), 'persona_id', 128);
  const personaId = personaBody ?? personaHdr ?? 'default';

  const emotionBody = parseEmotionScale(b.emotion_scale, { fromHeader: false });
  const emotionHdr = parseEmotionScale(getHeader(headers, 'x-moemem-emotion-scale'), { fromHeader: true });
  const emotionScale = emotionBody ?? emotionHdr ?? null;

  // Detect moemem_trainer self-requests (spec §2.3): never re-capture or recurse.
  const explicitNoContext = isObj && body.moemem_context === false;
  const isInternalTrainer = Boolean(
    explicitNoContext
    || (useMemory === false && explicitRecord === false)
    || String(getHeader(headers, 'x-moemem-internal') || '').toLowerCase() === 'trainer',
  );

  // Strip `moemem` before forwarding to upstream OpenAI / Strata server.
  let forwardBody = body;
  if (isObj) {
    forwardBody = { ...body };
    delete forwardBody.moemem;
  }

  return {
    control: {
      use_memory: useMemory,
      record,
      explicit_record: explicitRecord,
      recall_mode: recallMode,
      session_id: sessionId,
      persona_id: personaId,
      emotion_scale: emotionScale,
      is_internal_trainer: isInternalTrainer,
    },
    forwardBody,
  };
}

/** Strip X-MoEMem-* and hop-by-hop headers before proxying upstream. */
export function sanitizeUpstreamHeaders(headers = {}, { upstreamHost, bodyLength } = {}) {
  const hopByHop = new Set([
    'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
    'te', 'trailer', 'transfer-encoding', 'upgrade', 'host', 'content-length',
  ]);
  const out = {};
  for (const [key, value] of Object.entries(headers)) {
    if (value === undefined) continue;
    const lower = key.toLowerCase();
    if (hopByHop.has(lower)) continue;
    if (lower.startsWith(MOEMEM_HEADER_PREFIX)) continue;
    out[key] = value;
  }
  if (upstreamHost) out.host = upstreamHost;
  if (typeof bodyLength === 'number') out['content-length'] = String(bodyLength);
  return out;
}
