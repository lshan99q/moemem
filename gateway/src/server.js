/**
 * Standalone MoEMem v4.0 Gateway HTTP Server (127.0.0.1:8082).
 * Routes:
 *   - `/v1/*`          -> OpenAI-compatible transparent proxy to Strata
 *   - `/api/moemem/*`  -> Management & dashboard API (same-origin + optional Bearer token)
 *   - `/ui/*` & `/`    -> Standalone WebUI SPA (zero DSH dependency)
 *   - `/healthz`       -> Gateway liveness probe
 */
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import { fileURLToPath } from 'node:url';
import { MoememRuntime } from './core/runtime.js';
import { createHttpAdapter, API_PREFIX } from './core/http.js';
import { createOpenAiProxy } from './proxy.js';

const WEB_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), './web');

const STATIC_FILES = {
  '/ui': { file: 'index.html', type: 'text/html; charset=utf-8' },
  '/ui/': { file: 'index.html', type: 'text/html; charset=utf-8' },
  '/ui/index.html': { file: 'index.html', type: 'text/html; charset=utf-8' },
  '/ui/app.js': { file: 'app.js', type: 'application/javascript; charset=utf-8' },
  '/ui/style.css': { file: 'style.css', type: 'text/css; charset=utf-8' },
};

function serveStatic(res, pathname) {
  const vendor = /^\/ui\/vendor\/morphicons\/([A-Za-z0-9._-]+)$/.exec(pathname);
  if (vendor) {
    const name = vendor[1];
    const full = path.join(WEB_DIR, 'vendor', 'morphicons', name);
    if (!name.endsWith('.js') && name !== 'LICENSE' || !fs.existsSync(full)) {
      res.writeHead(404, { 'content-type': 'text/plain; charset=utf-8' });
      res.end('not found');
      return true;
    }
    const buf = fs.readFileSync(full);
    res.writeHead(200, {
      'content-type': name.endsWith('.js') ? 'application/javascript; charset=utf-8' : 'text/plain; charset=utf-8',
      'content-length': buf.length,
      'cache-control': 'public, max-age=3600',
    });
    res.end(buf);
    return true;
  }
  const entry = STATIC_FILES[pathname];
  if (!entry) return false;
  const fullPath = path.join(WEB_DIR, entry.file);
  if (!fs.existsSync(fullPath)) {
    res.writeHead(404, { 'content-type': 'text/plain; charset=utf-8' });
    res.end('WebUI asset not found');
    return true;
  }
  const content = fs.readFileSync(fullPath);
  res.writeHead(200, {
    'content-type': entry.type,
    'content-length': content.length,
    'cache-control': 'no-cache',
  });
  res.end(content);
  return true;
}

export function createGatewayServer(options = {}) {
  const host = options.host || process.env.MOEMEM_GATEWAY_HOST || '127.0.0.1';
  const port = options.port !== undefined ? Number(options.port) : Number(process.env.MOEMEM_GATEWAY_PORT || 8082);
  const upstream = options.upstream || process.env.MOEMEM_UPSTREAM || 'http://127.0.0.1:8081';
  const authToken = options.authToken !== undefined ? String(options.authToken) : String(process.env.MOEMEM_GATEWAY_TOKEN || '');
  const logger = options.logger || console;

  const runtimeConfig = { ...(options.config || {}) };
  if (options.dataDir) runtimeConfig.stateDir = options.dataDir;
  if (options.repoDir) runtimeConfig.repoDir = options.repoDir;
  if (upstream) runtimeConfig.apiBase = upstream;

  const runtime = options.runtime || new MoememRuntime({
    config: runtimeConfig,
    logger,
    timers: options.timers !== false,
    fetchImpl: options.fetchImpl,
    spawnImpl: options.spawnImpl,
    now: options.now,
    autoInitBootstrap: options.autoInitBootstrap,
    autoDefaultExpert: options.autoDefaultExpert,
  });

  const apiHandler = createHttpAdapter(runtime, {
    logger,
    authToken,
    requireOwnerPeer: false,
    allowedOrigins: options.allowedOrigins || [],
  });

  const proxyHandler = createOpenAiProxy({
    runtime,
    upstreamUrl: upstream,
    logger,
  });

  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
      const pathname = url.pathname;

      if (pathname === '/healthz') {
        const body = JSON.stringify({ ok: true, service: 'moemem-gateway', version: '4.0.0', sleeping: runtime.isSleeping() });
        res.writeHead(200, {
          'content-type': 'application/json; charset=utf-8',
          'content-length': Buffer.byteLength(body),
          'cache-control': 'no-store',
        });
        res.end(body);
        return;
      }

      if (pathname === '/') {
        res.writeHead(302, { location: '/ui' });
        res.end();
        return;
      }

      if (pathname.startsWith('/v1/')) {
        await proxyHandler(req, res);
        return;
      }

      if (pathname === API_PREFIX || pathname.startsWith(`${API_PREFIX}/`)) {
        await apiHandler(req, res, { principal: { kind: 'owner' } });
        return;
      }

      if (serveStatic(res, pathname)) return;

      const notFound = JSON.stringify({ ok: false, error: 'not found' });
      res.writeHead(404, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(notFound) });
      res.end(notFound);
    } catch (error) {
      logger?.error?.(`[moemem-gateway] unhandled error: ${error?.stack || error}`);
      if (!res.headersSent) {
        const payload = JSON.stringify({ ok: false, error: error?.message || 'internal error' });
        res.writeHead(500, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(payload) });
        res.end(payload);
      } else if (!res.writableEnded) {
        res.end();
      }
    }
  });

  return {
    server,
    runtime,
    host,
    port,
    upstream,
    async start() {
      runtime.start();
      await new Promise((resolve, reject) => {
        server.once('error', reject);
        server.listen(port, host, () => {
          server.off('error', reject);
          resolve();
        });
      });
      const addr = server.address();
      const actualPort = typeof addr === 'object' && addr ? addr.port : port;
      return { host, port: actualPort, url: `http://${host}:${actualPort}` };
    },
    async stop() {
      await new Promise((resolve) => server.close(() => resolve()));
      runtime.dispose();
    },
  };
}
