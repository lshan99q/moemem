import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createGatewayServer } from '../src/server.js';
import { buildZeroMemoryFile } from '../src/core/experts.js';
import { renderBackupName, createBackup } from '../src/core/backup.js';
import { openDatabase, closeDatabase } from '../src/core/db.js';
import { Ledger } from '../src/core/ledger.js';
import { parseSafetensors } from '../src/core/safetensors.js';

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-exp-'));
const CFG = { engine: { memoryLayers: '20-21', memoryRank: 64 } };

async function boot(dir, extra = {}) {
  const gw = createGatewayServer({
    host: '127.0.0.1', port: 0, upstream: 'http://127.0.0.1:19999', dataDir: dir, timers: false,
    autoInitBootstrap: false, config: { ...CFG, ...(extra.config || {}) }, ...extra.opts,
  });
  const started = await gw.start();
  const call = async (method, p, body) => {
    const res = await fetch(started.url + '/api/moemem' + p, {
      method, headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body),
    });
    return { status: res.status, json: await res.json() };
  };
  return { gw, call, url: started.url };
}

test('fresh install: needsOnboarding, then two isolated experts with different rank/init, switching and isolation', async () => {
  const dir = tmp();
  const { gw, call } = await boot(dir);
  try {
    let r = await call('GET', '/experts');
    assert.equal(r.json.needsOnboarding, true);
    assert.deepEqual(r.json.experts, []);
    assert.equal(fs.existsSync(path.join(dir, 'moemem.db')), false, 'no root db on fresh install');

    r = await call('POST', '/experts', { name: '', rank: 64 });
    assert.equal(r.status, 400);
    r = await call('POST', '/experts', { name: '坏', rank: 0 });
    assert.equal(r.status, 400);

    r = await call('POST', '/experts', { name: '小柚', rank: 64, initMode: 'zero', hidden: 16 });
    assert.equal(r.status, 200);
    const a = r.json.expert;
    assert.equal(a.initMode, 'zero');
    assert.equal(a.snapshots[0].version, 'v0');
    gw.runtime.ledger.createMemory({ summary: '小柚的记忆', status: 'internalized' });

    r = await call('POST', '/experts', { name: '小白', rank: 128, initMode: 'bootstrap', hidden: 16 });
    const b = r.json.expert;
    assert.notEqual(a.dir, b.dir);
    assert.equal(b.rank, 128);
    assert.equal(b.bootstrapPending, true, 'no matching prebuilt prior => pending flag');
    assert.equal(gw.runtime.activeExpert.id, b.id);
    assert.equal(gw.runtime.ledger.listMemories().length, 0, 'isolated ledger');
    const wb = parseSafetensors(fs.readFileSync(path.join(b.dir, 'memory.safetensors')), { requireMoemem: true });
    assert.equal(wb.metadata.rank, '128');
    assert.equal(parseSafetensors(fs.readFileSync(path.join(dir, 'memory.safetensors')), { requireMoemem: true }).metadata.rank, '128', 'root weights follow active expert');
    gw.runtime.ledger.createMemory({ summary: '小白的记忆', status: 'internalized' });

    r = await call('POST', '/experts/' + a.id + '/activate', {});
    assert.equal(r.json.activeExpertId, a.id);
    assert.deepEqual(gw.runtime.ledger.listMemories().map((m) => m.summary), ['小柚的记忆']);
    assert.equal(parseSafetensors(fs.readFileSync(path.join(dir, 'memory.safetensors')), { requireMoemem: true }).metadata.rank, '64');

    r = await call('GET', '/experts');
    assert.equal(r.json.experts.find((x) => x.id === b.id).memoryCount, 1);
    assert.equal(r.json.activeExpertId, a.id);
    assert.equal((await call('GET', '/experts/' + b.id + '/snapshots')).json.items.length, 1);

    gw.runtime.pipelineActive = true;
    assert.equal((await call('POST', '/experts/' + b.id + '/activate', {})).status, 409);
    assert.equal((await call('DELETE', '/experts/' + b.id)).status, 409);
    gw.runtime.pipelineActive = false;

    r = await call('DELETE', '/experts/' + a.id);
    assert.equal(r.json.activeExpertId, b.id);
    assert.equal(fs.existsSync(a.dir), false);
    assert.equal(gw.runtime.activeExpert.id, b.id);
    r = await call('DELETE', '/experts/' + b.id);
    assert.equal(r.json.needsOnboarding, true);
  } finally { await gw.stop(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test('bootstrap init copies a matching prebuilt v0 prior; snapshot rollback and naming-rule export per expert', async () => {
  const dir = tmp();
  const prior = path.join(dir, 'prior.safetensors');
  fs.writeFileSync(prior, buildZeroMemoryFile({ layers: '20-21', rank: 64, hidden: 16 }));
  const { gw, call } = await boot(dir, { config: { bootstrapAssetPath: prior, backup: { namePattern: 'W-{expert}-{version}-{rank}.safetensors' } } });
  try {
    const r = await call('POST', '/experts', { name: '白模', rank: 64, initMode: 'bootstrap' });
    const ex = r.json.expert;
    assert.equal(ex.bootstrapPending, false);
    assert.equal(ex.snapshots[0].reason, 'bootstrap_prior');
    const exp = await call('POST', '/experts/' + ex.id + '/export', { version: 'v0' });
    assert.equal(exp.status, 200);
    assert.equal(exp.json.name, 'W-白模-v0-64.safetensors');
    assert.equal(fs.existsSync(exp.json.path), true);
    const exp2 = await call('POST', '/experts/' + ex.id + '/export', { version: 'v0' });
    assert.equal(exp2.json.name, 'W-白模-v0-64-2.safetensors', 'duplicate names get a suffix');
    const rb = await call('POST', '/experts/' + ex.id + '/rollback', { version: 'v0' });
    assert.equal(rb.status, 200);
    assert.equal((await call('POST', '/experts/' + ex.id + '/rollback', {})).status, 400);
  } finally { await gw.stop(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test('legacy single-store data is adopted zero-copy as the default expert and never deleted', async () => {
  const dir = tmp();
  const db = openDatabase(path.join(dir, 'moemem.db'));
  new Ledger(db).createMemory({ summary: '老数据', status: 'internalized' });
  closeDatabase(db);
  fs.writeFileSync(path.join(dir, 'memory.safetensors'), buildZeroMemoryFile({ layers: '20-21', rank: 64, hidden: 16 }));
  const before = fs.statSync(path.join(dir, 'moemem.db')).size;
  const { gw, call } = await boot(dir);
  try {
    const reg = JSON.parse(fs.readFileSync(path.join(dir, 'experts.json'), 'utf8'));
    assert.equal(reg.activeExpertId, 'default');
    assert.equal(reg.experts[0].dataDir, dir);
    let r = await call('GET', '/experts');
    assert.equal(r.json.needsOnboarding, false);
    assert.equal(r.json.experts[0].isLegacyDefault, true);
    assert.equal(r.json.experts[0].memoryCount, 1);
    assert.deepEqual(gw.runtime.ledger.listMemories().map((m) => m.summary), ['老数据']);
    assert.ok(fs.statSync(path.join(dir, 'moemem.db')).size >= before);

    r = await call('POST', '/experts', { name: '新专家', rank: 64, initMode: 'zero', hidden: 16 });
    assert.equal(gw.runtime.ledger.listMemories().length, 0);
    await call('POST', '/experts/default/activate', {});
    assert.equal(gw.runtime.ledger.listMemories().length, 1);
    r = await call('DELETE', '/experts/default');
    assert.equal(r.json.removedFiles, false);
    assert.equal(fs.existsSync(path.join(dir, 'moemem.db')), true, 'legacy db survives unregister');
  } finally { await gw.stop(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test('backup.namePattern: placeholders, traversal sanitising, preview API, persisted setting and real backup file', async () => {
  const now = new Date(2026, 11, 26, 17, 5, 9).getTime();
  const vars = { expert: '小柚', expertId: 'exp_x', version: 'v12', rank: 256 };
  assert.equal(renderBackupName('{expert}_{version}_{rank}_{date}_{time}', vars, now), '小柚_v12_256_20261226_170509.safetensors');
  assert.equal(renderBackupName('{expertId}-{timestamp}.safetensors', vars, now), 'exp_x-' + Math.floor(now / 1000) + '.safetensors');
  for (const evil of ['../../etc/passwd', '..\\..\\x', '/abs/{expert}', '{expert}/../..//y']) {
    const out = renderBackupName(evil, vars, now);
    assert.equal(/[\\/]/.test(out), false, out);
    assert.equal(out.includes('..'), false, out);
    assert.ok(out.endsWith('.safetensors'));
  }
  assert.equal(renderBackupName('{expert}', { expert: '../../a/b' }, now).includes('/'), false);

  const dir = tmp();
  const { gw, call } = await boot(dir, { opts: { autoDefaultExpert: true } });
  try {
    const pv = await call('GET', '/backup/preview?pattern=' + encodeURIComponent('{expert}-{rank}'));
    assert.equal(pv.json.preview, '默认专家-64.safetensors');
    assert.equal((await call('POST', '/backup', { namePattern: '' })).status, 400);
    const saved = await call('POST', '/backup', { namePattern: 'B_{expert}_{version}', dir: path.join(dir, 'bk') });
    assert.equal(saved.json.settings.namePattern, 'B_{expert}_{version}');
    fs.writeFileSync(path.join(dir, 'memory.safetensors'), buildZeroMemoryFile({ layers: '20-21', rank: 64, hidden: 16 }));
    const run = await call('POST', '/backup', { namePattern: 'B_{expert}_{version}', dir: path.join(dir, 'bk'), action: 'run' });
    assert.equal(run.status, 200);
    assert.ok(fs.readdirSync(path.join(dir, 'bk')).includes('B_默认专家_v0.safetensors'));
    assert.equal(JSON.parse(fs.readFileSync(path.join(dir, 'config.json'), 'utf8')).stateDir, dir, 'config.json keeps root stateDir');
  } finally { await gw.stop(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test('WebUI: 4-page hash nav, morphicons vendored and served offline', async () => {
  const dir = tmp();
  const { gw, url } = await boot(dir);
  try {
    const app = await (await fetch(url + '/ui/app.js')).text();
    for (const page of ['dashboard', 'experts', 'ledger', 'settings']) assert.ok(app.includes("id: '" + page + "'"));
    assert.ok(app.includes('needsOnboarding') && app.includes('name-pattern') && app.includes('mm-switch'));
    assert.equal(app.includes('http://') || app.includes('https://'), false, 'no CDN');
    const css = await (await fetch(url + '/ui/style.css')).text();
    assert.ok(css.includes('.mm-nav') && css.includes('.mm-pulse'));
    for (const credit of ['Yaya12085', 'AyuuLima', 'Zadrus', 'aadium', 'Javierrocadev']) assert.ok(css.includes('Uiverse.io by ' + credit), credit);
    assert.ok(app.includes('mm-diamonds') && app.includes('NAV_ALT'));
    for (const f of ['dom.js', 'index.js', 'LICENSE']) {
      const res = await fetch(url + '/ui/vendor/morphicons/' + f);
      assert.equal(res.status, 200, f);
    }
    assert.equal((await fetch(url + '/ui/vendor/morphicons/..%2f..%2fserver.js')).status, 404);
    assert.equal((await fetch(url + '/ui/vendor/morphicons/nope.js')).status, 404);
    assert.equal((await fetch(url + '/api/moemem/experts')).status, 200);
  } finally { await gw.stop(); fs.rmSync(dir, { recursive: true, force: true }); }
});
