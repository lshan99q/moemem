/**
 * OpenAI-compatible transparent reverse proxy with zero-TTFT SSE passthrough,
 * async side-channel capture, and sleep-period policy enforcement
 * (V4_GATEWAY_REFACTOR_SPEC §2, §4.1).
 */
import http from 'node:http';
import https from 'node:https';
import { StringDecoder } from 'node:string_decoder';
import { ApiError, isApiError } from './core/errors.js';
import { parseMoememControl, sanitizeUpstreamHeaders } from './control.js';
import { extractLatestUserTurn, shouldCaptureTurn, prepareCapturedTurn } from './capture.js';

const MAX_CHAT_BODY_BYTES = 16 * 1024 * 1024;
const MAX_NON_STREAM_CAPTURE_BYTES = 2 * 1024 * 1024;

/** Lightweight incremental SSE parser that accumulates assistant text without blocking the stream. */
export class SseCollector {
  constructor() {
    this.decoder = new StringDecoder('utf8');
    this.buffer = '';
    this.parts = [];
    this.hadToolCalls = false;
    this.done = false;
  }

  push(chunk) {
    if (!chunk || chunk.length === 0) return;
    this.buffer += this.decoder.write(chunk);
    let idx = this.buffer.indexOf('\n');
    while (idx !== -1) {
      const line = this.buffer.slice(0, idx).replace(/\r$/, '');
      this.buffer = this.buffer.slice(idx + 1);
      this._processLine(line);
      idx = this.buffer.indexOf('\n');
    }
  }

  end() {
    this.buffer += this.decoder.end();
    if (this.buffer) {
      for (const raw of this.buffer.split('\n')) {
        this._processLine(raw.replace(/\r$/, ''));
      }
      this.buffer = '';
    }
  }

  _processLine(line) {
    if (!line.startsWith('data:')) return;
    const payload = line.slice(5).trim();
    if (!payload) return;
    if (payload === '[DONE]') {
      this.done = true;
      return;
    }
    try {
      const obj = JSON.parse(payload);
      const choice = Array.isArray(obj?.choices) ? obj.choices[0] : null;
      const delta = choice?.delta;
      if (delta && typeof delta === 'object') {
        if (typeof delta.content === 'string' && delta.content) {
          this.parts.push(delta.content);
        }
        if (Array.isArray(delta.tool_calls) && delta.tool_calls.length > 0) {
          this.hadToolCalls = true;
        }
      }
    } catch {
      // Ignore malformed / partial keepalive JSON lines.
    }
  }

  text() {
    return this.parts.join('');
  }
}

function sendOpenAiError(res, status, message, { type = 'invalid_request_error', code = null, retryAfter = null } = {}) {
  const payload = {
    error: {
      message: String(message || 'gateway error'),
      type,
      ...(code ? { code } : {}),
    },
  };
  const text = JSON.stringify(payload);
  const headers = {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'content-length': Buffer.byteLength(text),
  };
  if (retryAfter !== null && retryAfter !== undefined) headers['retry-after'] = String(retryAfter);
  res.writeHead(status, headers);
  res.end(text);
}

function readRequestBody(req, limitBytes = MAX_CHAT_BODY_BYTES) {
  return new Promise((resolve, reject) => {
    let total = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > limitBytes) {
        reject(new ApiError(413, 'request body too large'));
        req.destroy?.();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', (error) => reject(new ApiError(400, `failed to read body: ${error.message}`)));
  });
}

function filterResponseHeaders(headers = {}) {
  const hopByHop = new Set([
    'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
    'te', 'trailer', 'upgrade',
  ]);
  const out = {};
  for (const [k, v] of Object.entries(headers)) {
    if (v === undefined) continue;
    if (hopByHop.has(k.toLowerCase())) continue;
    out[k] = v;
  }
  return out;
}

/**
 * Create the `/v1/*` proxy handler.
 * @param {{runtime: import('./core/runtime.js').MoememRuntime, upstreamUrl?: string, logger?: object}} options
 */
export function createOpenAiProxy({ runtime, upstreamUrl, logger = null } = {}) {
  function getUpstreamUrl() {
    const raw = upstreamUrl || runtime?.config?.apiBase || 'http://127.0.0.1:8081';
    return new URL(raw);
  }

  function forwardRaw(req, res, targetUrl, { bodyBuffer = null, headersOverride = null, onStreamEnd = null, collectSse = false } = {}) {
    const transport = targetUrl.protocol === 'https:' ? https : http;
    const outHeaders = headersOverride || sanitizeUpstreamHeaders(req.headers, {
      upstreamHost: targetUrl.host,
      bodyLength: bodyBuffer ? bodyBuffer.length : undefined,
    });

    return new Promise((resolve) => {
      let clientAborted = false;
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        resolve();
      };

      const upstreamReq = transport.request({
        protocol: targetUrl.protocol,
        hostname: targetUrl.hostname,
        port: targetUrl.port || (targetUrl.protocol === 'https:' ? 443 : 80),
        method: req.method,
        path: `${targetUrl.pathname}${targetUrl.search}`,
        headers: outHeaders,
      }, (upstreamRes) => {
        const status = upstreamRes.statusCode || 502;
        const contentType = String(upstreamRes.headers['content-type'] || '').toLowerCase();
        const isSse = contentType.includes('text/event-stream');
        const isJson = contentType.includes('application/json');
        const resHeaders = filterResponseHeaders(upstreamRes.headers);
        if (isSse) {
          resHeaders['cache-control'] = resHeaders['cache-control'] || 'no-cache';
          resHeaders['x-accel-buffering'] = 'no';
        }
        res.writeHead(status, resHeaders);
        res.flushHeaders?.();

        const sseCollector = (collectSse && isSse) ? new SseCollector() : null;
        const jsonChunks = (collectSse && !isSse && isJson) ? [] : null;
        let jsonBytes = 0;

        // Zero-TTFT streaming: forward EVERY chunk immediately before side-channel decoding.
        upstreamRes.on('data', (chunk) => {
          if (!res.writableEnded && !res.destroyed) {
            res.write(chunk);
          }
          if (sseCollector) {
            sseCollector.push(chunk);
          } else if (jsonChunks && jsonBytes + chunk.length <= MAX_NON_STREAM_CAPTURE_BYTES) {
            jsonChunks.push(chunk);
            jsonBytes += chunk.length;
          }
        });

        upstreamRes.on('end', () => {
          if (!res.writableEnded) res.end();
          if (onStreamEnd && !clientAborted && status >= 200 && status < 300) {
            let assistantText = '';
            let hadToolCalls = false;
            if (sseCollector) {
              sseCollector.end();
              assistantText = sseCollector.text();
              hadToolCalls = sseCollector.hadToolCalls;
            } else if (jsonChunks && jsonChunks.length > 0) {
              try {
                const parsed = JSON.parse(Buffer.concat(jsonChunks).toString('utf8'));
                const msg = parsed?.choices?.[0]?.message;
                if (typeof msg?.content === 'string') assistantText = msg.content;
                if (Array.isArray(msg?.tool_calls) && msg.tool_calls.length > 0) hadToolCalls = true;
              } catch { /* ignore non-JSON */ }
            }
            setImmediate(() => {
              try {
                onStreamEnd({ assistantText, hadToolCalls });
              } catch (err) {
                logger?.warn?.(`[moemem-gateway] async capture error: ${err?.message || err}`);
              }
            });
          }
          finish();
        });

        upstreamRes.on('error', (err) => {
          logger?.warn?.(`[moemem-gateway] upstream response error: ${err?.message || err}`);
          if (!res.headersSent) {
            sendOpenAiError(res, 502, `upstream stream error: ${err.message}`, { type: 'server_error', code: 'upstream_error' });
          } else if (!res.writableEnded) {
            res.end();
          }
          finish();
        });
      });

      upstreamReq.on('error', (err) => {
        if (clientAborted) { finish(); return; }
        logger?.warn?.(`[moemem-gateway] upstream request error: ${err?.message || err}`);
        if (!res.headersSent) {
          sendOpenAiError(res, 502, `upstream unavailable: ${err.message}`, { type: 'server_error', code: 'upstream_unavailable' });
        }
        finish();
      });

      res.on('close', () => {
        if (!res.writableEnded) {
          clientAborted = true;
          upstreamReq.destroy();
          finish();
        }
      });

      if (bodyBuffer !== null) {
        upstreamReq.end(bodyBuffer);
      } else {
        req.pipe(upstreamReq);
      }
    });
  }

  return async function handleProxy(req, res) {
    const method = String(req.method || 'GET').toUpperCase();
    const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
    const base = getUpstreamUrl();
    const targetUrl = new URL(`${reqUrl.pathname}${reqUrl.search}`, base);

    const isChatCompletions = method === 'POST' && reqUrl.pathname.replace(/\/+$/, '') === '/v1/chat/completions';
    if (!isChatCompletions) {
      await forwardRaw(req, res, targetUrl);
      return;
    }

    let rawBuffer;
    try {
      rawBuffer = await readRequestBody(req, MAX_CHAT_BODY_BYTES);
    } catch (error) {
      const status = isApiError(error) ? error.status : 400;
      sendOpenAiError(res, status, error.message);
      return;
    }

    let parsedBody;
    try {
      parsedBody = rawBuffer.length > 0 ? JSON.parse(rawBuffer.toString('utf8')) : {};
    } catch {
      sendOpenAiError(res, 400, 'invalid JSON request body', { code: 'invalid_json' });
      return;
    }

    if (!parsedBody || typeof parsedBody !== 'object' || Array.isArray(parsedBody)) {
      sendOpenAiError(res, 400, 'request body must be a JSON object', { code: 'invalid_body' });
      return;
    }

    let control;
    let forwardBody;
    try {
      const parsed = parseMoememControl(parsedBody, req.headers, {
        defaultRecallMode: runtime?.config?.recallMode || 'context_fallback',
      });
      control = parsed.control;
      forwardBody = parsed.forwardBody;
    } catch (error) {
      const status = isApiError(error) ? error.status : 400;
      sendOpenAiError(res, status, error.message, { code: 'invalid_moemem_control' });
      return;
    }

    // Sleep-period policy enforcement (spec §4.1) — internal trainer passes straight through.
    if (runtime && runtime.isSleeping() && !control.is_internal_trainer) {
      const policy = runtime.config?.sleepPolicy || 'reject';
      if (policy === 'reject') {
        const msg = runtime.config?.sleepRejectMessage || 'MoEMem is sleeping to consolidate memories, please retry later.';
        sendOpenAiError(res, 503, msg, { type: 'service_unavailable', code: 'moemem_sleeping', retryAfter: 30 });
        return;
      }
      if (policy === 'wake') {
        await runtime.wakeFromSleep();
      } else if (policy === 'queue') {
        const waitRes = await runtime.waitForSleepEnd(runtime.config?.sleepQueueTimeoutMs || 120000);
        if (waitRes.timedOut) {
          const msg = runtime.config?.sleepRejectMessage || 'MoEMem is still sleeping (queue timeout), please retry later.';
          sendOpenAiError(res, 503, msg, { type: 'service_unavailable', code: 'moemem_sleep_queue_timeout', retryAfter: 30 });
          return;
        }
      }
    }

    // Translate MoEMem control into Strata internal per-request flags (while `body.moemem` stays stripped).
    if (control.recall_mode === 'off' || control.use_memory === false) {
      forwardBody.moemem_use_memory = false;
      forwardBody.moemem_context = false;
    } else {
      forwardBody.moemem_use_memory = true;
      if (control.recall_mode === 'weight_only') {
        forwardBody.moemem_context = false;
      } else if (forwardBody.moemem_context === undefined) {
        forwardBody.moemem_context = true;
      }
    }

    const forwardBuffer = Buffer.from(JSON.stringify(forwardBody), 'utf8');
    const outHeaders = sanitizeUpstreamHeaders(req.headers, {
      upstreamHost: targetUrl.host,
      bodyLength: forwardBuffer.length,
    });
    outHeaders['content-type'] = 'application/json';

    const { userText, hasToolMessages } = extractLatestUserTurn(forwardBody.messages);

    const sessionIncognito = runtime ? runtime.isIncognitoFor(control.session_id) : false;
    const mayCapture = Boolean(
      runtime
      && !control.is_internal_trainer
      && control.explicit_record !== false
      && runtime.config?.captureEnabled !== false
      && !runtime.paused
      && !sessionIncognito
    );

    await forwardRaw(req, res, targetUrl, {
      bodyBuffer: forwardBuffer,
      headersOverride: outHeaders,
      collectSse: mayCapture,
      onStreamEnd: mayCapture ? ({ assistantText, hadToolCalls }) => {
        const ok = shouldCaptureTurn({
          capturePolicy: runtime.config?.capturePolicy || 'all',
          explicitRecord: control.explicit_record,
          captureEnabled: runtime.config?.captureEnabled !== false,
          paused: Boolean(runtime.paused),
          incognito: runtime.isIncognitoFor(control.session_id),
          isInternalTrainer: control.is_internal_trainer,
          userText,
          assistantText,
          hasTools: hasToolMessages,
          hadAssistantToolCalls: hadToolCalls,
        });
        if (!ok) return;
        const prepared = prepareCapturedTurn({
          userText,
          assistantText,
          refineAgentTurns: Boolean(runtime.config?.refineAgentTurns),
          maxChars: runtime.config?.maxTurnChars || 4000,
        });
        runtime.captureGatewayTurn({
          sessionId: control.session_id,
          userText: prepared.userText,
          assistantText: prepared.assistantText,
        });
      } : null,
    });
  };
}
