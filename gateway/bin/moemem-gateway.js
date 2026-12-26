#!/usr/bin/env node
/**
 * CLI entrypoint for MoEMem v4.0 Standalone Gateway.
 */
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createGatewayServer } from '../src/server.js';

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    if (token === '--help' || token === '-h') {
      args.help = true;
    } else if (token === '--host' && argv[i + 1]) {
      args.host = argv[++i];
    } else if (token === '--port' && argv[i + 1]) {
      args.port = Number(argv[++i]);
    } else if (token === '--upstream' && argv[i + 1]) {
      args.upstream = argv[++i];
    } else if (token === '--data-dir' && argv[i + 1]) {
      args.dataDir = argv[++i];
    } else if (token === '--repo-dir' && argv[i + 1]) {
      args.repoDir = argv[++i];
    } else if (token === '--token' && argv[i + 1]) {
      args.authToken = argv[++i];
    }
  }
  return args;
}

const cli = parseArgs(process.argv.slice(2));
if (cli.help) {
  process.stdout.write([
    'Usage: moemem-gateway [options]',
    '',
    'Options:',
    '  --host <addr>       Bind host (default: 127.0.0.1)',
    '  --port <num>        Bind port (default: 8082)',
    '  --upstream <url>    Upstream Strata OpenAI base URL (default: http://127.0.0.1:8081)',
    '  --data-dir <dir>    State directory (default: ~/.local/share/moemem)',
    '  --repo-dir <dir>    MoEMem repository root (default: auto-detected)',
    '  --token <secret>    Optional Bearer token for /api/moemem/* (env: MOEMEM_GATEWAY_TOKEN)',
    '  -h, --help          Show this help message',
    '',
  ].join('\n'));
  process.exit(0);
}

const defaultRepoDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const gw = createGatewayServer({
  host: cli.host,
  port: cli.port,
  upstream: cli.upstream,
  dataDir: cli.dataDir,
  repoDir: cli.repoDir || defaultRepoDir,
  authToken: cli.authToken,
});

const started = await gw.start();
console.log(`[moemem-gateway] listening on ${started.url} -> upstream ${gw.upstream}`);
console.log(`[moemem-gateway] WebUI available at ${started.url}/ui`);

const shutdown = async (sig) => {
  console.log(`[moemem-gateway] received ${sig}, shutting down...`);
  try { await gw.stop(); } catch { /* ignore */ }
  process.exit(0);
};
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));
