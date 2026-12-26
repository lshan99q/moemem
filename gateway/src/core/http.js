/**
 * HTTP API (CONTRACT.md §4.3). `routeApi` is pure and testable; the Node
 * adapter returned by `createHttpAdapter` plugs into ctx.webServer.register.
 */
import fs from 'node:fs';
import { ApiError, isApiError } from './errors.js';

export const API_PREFIX = '/api/moemem';
export const DEFAULT_BODY_LIMIT = 1024 * 1024;
export const IMPORT_BODY_LIMIT = 128 * 1024 * 1024;

function json(status, body) {
  return { status, body };
}

function requireBody(body) {
  return body && typeof body === 'object' && !Array.isArray(body) ? body : {};
}

function parseLimit(value, fallback = 50) {
  const number = Number(value);
  if (!Number.isFinite(number) || number <= 0) return fallback;
  return Math.min(1000, Math.floor(number));
}

/**
 * Route an API request.
 * @param {import('./runtime.js').MoememRuntime} runtime
 * @param {{method:string, pathname:string, query?:object, body?:object}} request
 * @returns {Promise<{status:number, body?:object, download?:{path:string, filename:string}}>}
 */
export async function routeApi(runtime, request) {
  const method = String(request.method || 'GET').toUpperCase();
  const rawPath = String(request.pathname || '/');
  const pathname = rawPath.length > 1 ? rawPath.replace(/\/+$/, '') : rawPath;
  if (!pathname.startsWith(API_PREFIX)) throw new ApiError(404, 'not found');
  let segments;
  try {
    segments = pathname.slice(API_PREFIX.length).split('/').filter(Boolean).map((part) => decodeURIComponent(part));
  } catch {
    throw new ApiError(400, 'invalid path encoding');
  }
  const query = request.query || {};
  const body = requireBody(request.body);
  const route = `${method} /${segments.join('/')}`;

  switch (route) {
    case 'GET /status':
      return json(200, await runtime.getStatus());

    case 'GET /experts':
      return json(200, { ok: true, ...runtime.listExperts() });

    case 'POST /experts':
      return json(200, { ok: true, ...(await runtime.createExpert(body)) });

    case 'GET /backup/preview':
      return json(200, { ok: true, pattern: query.pattern ?? null, preview: runtime.previewBackupName(query.pattern) });

    case 'GET /stats':
      return json(200, { ok: true, ...runtime.getDashboardStats() });

    case 'GET /ledger': {
      const items = runtime.ledger.listMemories({
        category: typeof query.category === 'string' && query.category ? query.category : undefined,
        status: typeof query.status === 'string' && query.status ? query.status : undefined,
        q: typeof query.q === 'string' ? query.q : undefined,
      });
      return json(200, { ok: true, items });
    }

    case 'POST /memories': {
      const item = runtime.saveMemory(body);
      return json(200, { ok: true, item });
    }

    case 'GET /memories': {
      return json(200, { ok: true, items: runtime.ledger.listMemories() });
    }

    case 'GET /config':
      return json(200, { ok: true, config: runtime.getConfig() });

    case 'POST /config':
      return json(200, { ok: true, config: runtime.updateConfig(body) });

    case 'GET /events':
      return json(200, { ok: true, items: runtime.ledger.listEvents(parseLimit(query.limit, 50)) });

    case 'GET /backup':
      return json(200, { ok: true, ...runtime.getBackup() });

    case 'POST /backup':
      return json(200, { ok: true, ...runtime.updateBackup(body) });

    case 'GET /snapshots':
      return json(200, { ok: true, items: runtime.listSnapshots() });

    case 'POST /snapshots/export':
      return json(200, { ok: true, ...runtime.exportSnapshot(typeof body.version === 'string' ? body.version : null) });

    case 'POST /snapshots/import':
      return json(200, { ok: true, ...(await runtime.importSnapshot(body)) });

    case 'POST /actions/consolidate': {
      // Start asynchronously; the client polls /status for progress.
      runtime.startConsolidation('manual');
      return json(200, { ok: true, started: true });
    }

    case 'POST /actions/pause':
      return json(200, { ok: true, ...runtime.setPaused(body.paused) });

    case 'POST /actions/incognito':
      return json(200, {
        ok: true,
        ...runtime.setIncognito(body.incognito, body.sessionId),
      });

    case 'POST /actions/reload':
      return json(200, { ok: true, ...(await runtime.reloadMemory()) });

    case 'POST /actions/cancel':
      return json(200, { ok: true, ...runtime.cancelJob() });

    case 'POST /actions/bootstrap':
      return json(200, { ok: true, ...(await runtime.generateBootstrap(body)) });

    case 'POST /actions/reset-bootstrap':
      return json(200, { ok: true, ...(await runtime.resetToBootstrap(body)) });
  }

  if (segments[0] === 'experts' && segments.length >= 2) {
    const id = segments[1];
    const action = segments[2];
    if (method === 'POST' && action === 'activate' && segments.length === 3) return json(200, { ok: true, ...(await runtime.activateExpert(id)) });
    if (method === 'GET' && action === 'snapshots' && segments.length === 3) return json(200, { ok: true, items: runtime.listExpertSnapshots(id) });
    if (method === 'POST' && action === 'rollback' && segments.length === 3) return json(200, { ok: true, ...(await runtime.rollbackExpert(id, body.version)) });
    if (method === 'POST' && action === 'export' && segments.length === 3) return json(200, { ok: true, ...runtime.exportExpertSnapshot(id, body.version) });
    if (method === 'DELETE' && segments.length === 2) return json(200, { ok: true, ...(await runtime.deleteExpert(id)) });
  }

  if (segments[0] === 'memories' && segments.length === 2) {
    const id = segments[1];
    if (method === 'DELETE') {
      runtime.forgetMemory(id);
      return json(200, { ok: true, id });
    }
  }
  if (segments[0] === 'memories' && segments.length === 3) {
    const id = segments[1];
    const action = segments[2];
    if (method === 'POST' && action === 'pin') {
      const item = runtime.pinMemory(id, body.pinned);
      return json(200, { ok: true, item });
    }
    if (method === 'POST' && action === 'confirm') {
      const item = runtime.confirmMemory(id);
      return json(200, { ok: true, item });
    }
    if (method === 'POST' && action === 'reject') {
      const id2 = runtime.rejectMemory(id).id;
      return json(200, { ok: true, id: id2 });
    }
  }
  if (segments[0] === 'snapshots' && segments.length === 3) {
    const version = segments[1];
    const action = segments[2];
    if (method === 'POST' && action === 'rollback') {
      return json(200, { ok: true, ...(await runtime.rollbackSnapshot(version)) });
    }
    if (method === 'GET' && action === 'download') {
      const file = runtime.downloadSnapshot(version);
      return { status: 200, download: { path: file.path, filename: file.filename } };
    }
  }

  throw new ApiError(404, 'not found');
}

/**
 * Same-origin check: when an Origin header is present its host must match the
 * request Host (or an explicitly allowed origin).
 */
export function isSameOrigin(headers, allowedOrigins = []) {
  const origin = headers.origin ?? headers.Origin;
  if (!origin) return true;
  const host = headers.host ?? headers.Host;
  try {
    const parsed = new URL(String(origin));
    if (allowedOrigins.includes(parsed.origin)) return true;
    return Boolean(host) && parsed.host === String(host);
  } catch {
    return false;
  }
}

export function isOwnerPeer(peer) {
  return peer?.principal?.kind === 'owner';
}

function readBody(req, limit) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > limit) {
        reject(new ApiError(413, 'request body too large'));
        req.destroy?.();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', (error) => reject(new ApiError(400, `failed to read request body: ${error.message}`)));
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

/**
 * Create the Node request handler registered with ctx.webServer.
 * @param {import('./runtime.js').MoememRuntime} runtime
 * @param {{allowedOrigins?: string[], bodyLimit?: number, logger?: object}} [options]
 */
export function isValidBearerToken(headers, expectedToken) {
  if (!expectedToken) return true;
  const auth = String(headers.authorization ?? headers.Authorization ?? '');
  if (!auth.toLowerCase().startsWith('bearer ')) return false;
  const supplied = auth.slice(7).trim();
  return supplied.length > 0 && supplied === expectedToken;
}

export function createHttpAdapter(runtime, options = {}) {
  const allowedOrigins = options.allowedOrigins || [];
  const bodyLimit = options.bodyLimit || DEFAULT_BODY_LIMIT;
  const logger = options.logger || runtime.logger || null;
  const authToken = typeof options.authToken === 'string' ? options.authToken.trim() : '';
  const requireOwnerPeer = options.requireOwnerPeer !== false;

  return async function handleHttp(req, res, peer) {
    const method = String(req.method || 'GET').toUpperCase();
    const headers = req.headers || {};
    try {
      if (requireOwnerPeer && !isOwnerPeer(peer)) throw new ApiError(403, 'forbidden: owner session required');
      if (authToken && !isValidBearerToken(headers, authToken)) throw new ApiError(401, 'unauthorized: invalid bearer token');
      if (!isSameOrigin(headers, allowedOrigins)) throw new ApiError(403, 'forbidden: cross-origin request');
      if (method !== 'GET' && method !== 'POST' && method !== 'DELETE') throw new ApiError(405, 'method not allowed');

      const url = new URL(req.url || '/', 'http://localhost');
      const query = Object.fromEntries(url.searchParams.entries());
      let body = {};
      if (method === 'POST' || method === 'DELETE') {
        const hasBody = Number(headers['content-length'] || 0) > 0 || Boolean(headers['transfer-encoding']);
        const contentType = String(headers['content-type'] || '');
        if (hasBody && !contentType.toLowerCase().includes('application/json')) {
          throw new ApiError(415, 'content-type must be application/json');
        }
        const limit = url.pathname.endsWith('/snapshots/import') ? Math.max(bodyLimit, IMPORT_BODY_LIMIT) : bodyLimit;
        const raw = await readBody(req, limit);
        if (raw.trim()) {
          try {
            body = JSON.parse(raw);
          } catch {
            throw new ApiError(400, 'invalid JSON body');
          }
        }
      }

      const result = await routeApi(runtime, { method, pathname: url.pathname, query, body });
      if (result.download) {
        const stat = fs.statSync(result.download.path);
        res.writeHead(200, {
          'content-type': 'application/octet-stream',
          'content-length': stat.size,
          'content-disposition': `attachment; filename="${result.download.filename.replace(/["\r\n]/g, '')}"`,
          'cache-control': 'no-store',
        });
        const stream = fs.createReadStream(result.download.path);
        stream.on('error', () => { try { res.destroy(); } catch { /* ignore */ } });
        stream.pipe(res);
        return;
      }
      sendJson(res, result.status, result.body);
    } catch (error) {
      const status = isApiError(error) ? error.status : 500;
      if (status >= 500 && !isApiError(error)) logger?.error?.(`[moemem] http error: ${error?.stack || error}`);
      if (res.headersSent) {
        try { res.end(); } catch { /* ignore */ }
        return;
      }
      const payload = { ok: false, error: error?.message || 'internal error' };
      if (isApiError(error) && error.extra) Object.assign(payload, error.extra);
      sendJson(res, status, payload);
    }
  };
}
