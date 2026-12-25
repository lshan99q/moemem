import fs from 'node:fs';
import path from 'node:path';

/** Build a minimal valid moemem safetensors buffer (for tests). */
export function makeSafetensors(version = 'v1', extraMetadata = {}) {
  const header = {
    __metadata__: { format: 'moemem-1', version: String(version), ...extraMetadata },
    w: { dtype: 'F32', shape: [1], data_offsets: [0, 4] },
  };
  let json = JSON.stringify(header);
  while (json.length % 8 !== 0) json += ' ';
  const buf = Buffer.alloc(8 + json.length + 4);
  buf.writeBigUInt64LE(BigInt(json.length), 0);
  buf.write(json, 8, 'utf8');
  return buf;
}

/**
 * Write an executable fake trainer script that mimics `moemem_trainer.pipeline`.
 * It reads the job JSON, prints progress lines and writes `<job>.result.json`.
 * Digest mode returns `items`; train mode writes a valid safetensors file.
 */
export function writeFakeTrainer(dir, options = {}) {
  const {
    items = [
      { action: 'add', summary: '老大喜欢猫', detail: '叫年糕', category: '人物与关系', queries: ['猫'] },
      { action: 'add', summary: '老大的手机号 13800000000', sensitive: true, category: '人物与关系' },
    ],
    fail = false,
    noResult = false,
    hang = false,
    metrics = { loss: 0.1, memory_gate_mean: 0.2, generic_gate_mean: 0.3, epochs: 1 },
  } = options;
  const file = path.join(dir, `fake-trainer-${fail ? 'fail' : noResult ? 'noresult' : hang ? 'hang' : 'ok'}`);
  const digestItems = JSON.stringify(items);
  const script = `#!/usr/bin/env node
const fs = require('node:fs');
const path = require('node:path');
const args = process.argv.slice(2);
const jobPath = args[args.indexOf('--job') + 1];
const job = JSON.parse(fs.readFileSync(jobPath, 'utf8'));
const dir = path.dirname(jobPath);
const resultPath = path.join(dir, job.job_id + '.result.json');
const emit = (obj) => process.stdout.write(JSON.stringify(obj) + '\\n');
emit({ type: 'progress', phase: job.mode === 'train' ? 'train' : 'digest', progress: 0.5, message: 'working' });
const finish = () => {
  ${fail ? `fs.writeFileSync(resultPath, JSON.stringify({ ok: false, mode: job.mode, error: 'fake failure' })); process.exit(1);` : ''}
  ${noResult ? `process.exit(0);` : ''}
  ${hang ? `process.on('SIGTERM', () => { fs.writeFileSync(resultPath, JSON.stringify({ ok: false, cancelled: true, error: 'cancelled' })); process.exit(130); }); setInterval(() => {}, 1000); return;` : ''}
  if (job.mode === 'digest') {
    fs.writeFileSync(resultPath, JSON.stringify({ ok: true, mode: 'digest', digest: { items: ${digestItems}, notes: 'fake' } }));
    process.exit(0);
  }
  const header = {
    __metadata__: { format: 'moemem-1', version: String(job.train.version) },
    w: { dtype: 'F32', shape: [1], data_offsets: [0, 4] },
  };
  let json = JSON.stringify(header);
  while (json.length % 8 !== 0) json += ' ';
  const buf = Buffer.alloc(8 + json.length + 4);
  buf.writeBigUInt64LE(BigInt(json.length), 0);
  buf.write(json, 8, 'utf8');
  fs.mkdirSync(path.dirname(job.train.output), { recursive: true });
  fs.writeFileSync(job.train.output, buf);
  fs.writeFileSync(resultPath, JSON.stringify({
    ok: true, mode: 'train', output: job.train.output, version: job.train.version,
    bytes: buf.length, layers: '20-35', rank: 4,
    metrics: ${JSON.stringify(metrics)},
    reloaded: true, elapsed_s: 0.01,
  }));
  process.exit(0);
};
setTimeout(finish, 10);
`;
  fs.writeFileSync(file, script);
  fs.chmodSync(file, 0o755);
  return file;
}

export function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function waitFor(predicate, { timeoutMs = 5000, intervalMs = 5, label = 'condition' } = {}) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    if (await predicate()) return;
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${label}`);
    await sleep(intervalMs);
  }
}

/** Wait until no consolidation pipeline or trainer job is running. */
export async function waitIdle(runtime, timeoutMs = 5000) {
  await waitFor(() => !runtime.trainer.isActive() && !runtime.pipelineActive, {
    timeoutMs,
    label: 'runtime idle',
  });
}
