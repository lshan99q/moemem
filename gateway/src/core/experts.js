/**
 * Multi-expert physical isolation (V4_1 spec §1): experts.json registry + per-expert
 * directories (moemem.db / memory.safetensors / snapshots / backups). Legacy single-store
 * data is adopted zero-copy as the "default" expert.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { ApiError } from './errors.js';
import { openDatabase, closeDatabase } from './db.js';
import { Ledger, nowIso } from './ledger.js';
import { MOEMEM_FORMAT, parseSafetensors } from './safetensors.js';
import { fetchEngineStatus, reloadEngine } from './engine.js';
import { Scheduler } from './scheduler.js';
import { TrainerRunner } from './trainer.js';
import { renderBackupName, uniqueFilePath, normalizeBackupSettings } from './backup.js';

export const ALLOWED_RANKS = [64, 128, 256, 512, 1024];
const SUBDIRS = ['jobs', 'snapshots', 'exports', 'backups', 'capture'];

export function registryPath(root) { return path.join(root, 'experts.json'); }

export function readRegistry(root) {
  let text;
  try { text = fs.readFileSync(registryPath(root), 'utf8'); } catch (error) {
    if (error && error.code === 'ENOENT') return null;
    throw error;
  }
  const obj = JSON.parse(text);
  if (!obj || !Array.isArray(obj.experts)) throw new Error('invalid experts.json');
  return { schemaVersion: 1, activeExpertId: obj.activeExpertId ?? null, experts: obj.experts };
}

export function writeRegistry(root, registry) {
  fs.mkdirSync(root, { recursive: true });
  const file = registryPath(root);
  const tmp = file + '.' + process.pid + '.' + Date.now() + '.tmp';
  fs.writeFileSync(tmp, JSON.stringify(registry, null, 2) + '\n', 'utf8');
  fs.renameSync(tmp, file);
}

/** Load experts.json or create it: legacy moemem.db => default expert (zero copy); fresh => empty. */
export function initRegistry(root, { autoDefault = false, rank = 64, layers = '20-35' } = {}) {
  const existing = readRegistry(root);
  if (existing) return existing;
  const registry = { schemaVersion: 1, activeExpertId: null, experts: [] };
  const dbFile = path.join(root, 'moemem.db');
  const legacy = fs.existsSync(dbFile);
  if (legacy || autoDefault) {
    let createdAt = nowIso(Date.now());
    if (legacy) { try { createdAt = nowIso(fs.statSync(dbFile).birthtimeMs || fs.statSync(dbFile).mtimeMs); } catch { /* keep now */ } }
    registry.experts.push({
      id: 'default', name: '默认专家', rank: Number(rank) || 64, layers, initMode: legacy ? 'legacy' : 'zero',
      createdAt, updatedAt: nowIso(Date.now()), dataDir: root,
    });
    registry.activeExpertId = 'default';
  }
  writeRegistry(root, registry);
  return registry;
}

export function resolveExpertDir(root, expert) {
  return expert.dataDir ? path.resolve(expert.dataDir) : path.join(root, 'experts', expert.id);
}

export function parseLayerList(spec) {
  const text = String(spec || '').trim();
  const range = /^(\d+)\s*-\s*(\d+)$/.exec(text);
  if (range) {
    const out = [];
    for (let i = Number(range[1]); i <= Number(range[2]); i += 1) out.push(i);
    return out;
  }
  const out = text.split(/[\s,]+/).filter(Boolean).map(Number);
  if (!out.length || out.some((n) => !Number.isInteger(n) || n < 0)) throw new ApiError(400, 'invalid layers: ' + text);
  return out;
}

/** Build a valid moemem-1 safetensors buffer with all-zero tensors. */
export function buildZeroMemoryFile({ layers, rank, hidden, version = 'v0', baseModel = '', extra = {} }) {
  const list = parseLayerList(layers);
  const header = {};
  let off = 0;
  const add = (name, dtype, shape, size) => {
    const n = shape.reduce((a, b) => a * b, 1) * size;
    header[name] = { dtype, shape, data_offsets: [off, off + n] };
    off += n;
  };
  for (const l of list) {
    add('layers.' + l + '.up', 'F16', [rank, hidden], 2);
    add('layers.' + l + '.down', 'F16', [hidden, rank], 2);
    add('layers.' + l + '.gate_w', 'F16', [hidden], 2);
    add('layers.' + l + '.gate_b', 'F32', [1], 4);
  }
  header.__metadata__ = {
    format: MOEMEM_FORMAT, version, layers: String(layers), rank: String(rank), hidden: String(hidden),
    base_model: String(baseModel || 'unknown'), created: new Date().toISOString(), ...extra,
  };
  const headerBytes = Buffer.from(JSON.stringify(header), 'utf8');
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(headerBytes.length), 0);
  return Buffer.concat([prefix, headerBytes, Buffer.alloc(off)]);
}

function expertIdFor(name) {
  const ascii = String(name).toLowerCase().replace(/[^a-z0-9]+/g, '').slice(0, 16) || 'expert';
  return 'exp_' + ascii + '_' + crypto.randomBytes(2).toString('hex');
}

function withTempLedger(dir, fn) {
  const db = openDatabase(path.join(dir, 'moemem.db'));
  try { return fn(new Ledger(db)); } finally { closeDatabase(db); }
}

function summarize(root, expert, ledger) {
  const dir = resolveExpertDir(root, expert);
  const snapshots = ledger.listSnapshots();
  let sizeBytes = null;
  try { sizeBytes = fs.statSync(path.join(dir, 'memory.safetensors')).size; } catch { /* none */ }
  const memories = ledger.listMemories();
  const lastSleep = ledger.listEvents(200).find((ev) => ev.type === 'sleep_finished' || ev.type === 'train_done');
  return {
    id: expert.id, name: expert.name, rank: expert.rank, layers: expert.layers, initMode: expert.initMode,
    bootstrapPending: Boolean(expert.bootstrapPending),
    createdAt: expert.createdAt, updatedAt: expert.updatedAt, dir, isLegacyDefault: expert.dataDir === root,
    sleepCount: ledger.countSleeps(), lastSleepAt: lastSleep ? lastSleep.at : null,
    currentVersion: snapshots[0]?.version ?? null, sizeBytes,
    memoryCount: memories.length,
    pendingBrainCount: memories.filter((m) => !m.consolidated && m.storedStatus !== 'archived').length,
    snapshots,
  };
}

export function installExpertMethods(Cls) {
  const P = Cls.prototype;

  P._unbindExpert = function _unbindExpert() {
    try { this.scheduler?.stop(); } catch { /* ignore */ }
    if (this.db) closeDatabase(this.db);
    this.db = null;
  };

  P._bindExpert = function _bindExpert(expert) {
    this.activeExpert = expert || null;
    const dir = expert ? resolveExpertDir(this.rootDir, expert) : this.rootDir;
    this.config.stateDir = dir;
    if (expert) {
      this.config.engine = { ...this.config.engine, memoryRank: expert.rank, memoryLayers: expert.layers || this.config.engine.memoryLayers };
      fs.mkdirSync(dir, { recursive: true });
      for (const sub of SUBDIRS) fs.mkdirSync(path.join(dir, sub), { recursive: true });
    }
    this.db = openDatabase(expert ? path.join(dir, 'moemem.db') : ':memory:');
    this.ledger = new Ledger(this.db);
    this.paused = Boolean(this.ledger.getSetting('paused', false));
    this.incognito = Boolean(this.ledger.getSetting('incognito', false));
    const sessions = this.ledger.getSetting('incognitoSessions', []);
    this.incognitoSessions = new Set(Array.isArray(sessions) ? sessions.map(String) : []);
    this.lastError = this.ledger.getSetting('lastError', null);
    this.lastWarning = this.ledger.getSetting('lastWarning', null);
    this.trainer = new TrainerRunner({
      getConfig: () => this.config, ledger: this.ledger, now: this.now, spawnImpl: this.spawnImpl, logger: this.logger,
    });
    this.scheduler = new Scheduler({
      getConfig: () => this.config, isPaused: () => this.paused, ledger: this.ledger,
      startJob: (trigger) => this._schedulerStart(trigger), now: this.now,
      tickMs: this.options.schedulerTickMs, idleRetryMs: this.options.idleRetryMs, onTrigger: this.options.onTrigger,
    });
    const latestTurn = this.ledger.latestTurnAt();
    if (latestTurn) {
      const time = Date.parse(latestTurn);
      if (Number.isFinite(time)) this.scheduler.onActivity(time);
    }
    if (this._started && this.timersEnabled && expert) this.scheduler.start();
  };

  P._backupNaming = function _backupNaming() {
    const ex = this.activeExpert;
    return {
      expert: ex ? ex.name : 'expert', expertId: ex ? ex.id : 'default',
      version: this.ledger?.listSnapshots?.()[0]?.version ?? 'v0', rank: ex ? ex.rank : (this.config.engine?.memoryRank ?? ''),
    };
  };

  P.previewBackupName = function previewBackupName(pattern) {
    const settings = normalizeBackupSettings(this.config.backup, this.config);
    return renderBackupName(typeof pattern === 'string' && pattern.trim() ? pattern : settings.namePattern, this._backupNaming(), this.now());
  };

  P._findExpert = function _findExpert(id) {
    const ex = this.registry.experts.find((x) => x.id === id);
    if (!ex) throw new ApiError(404, 'expert not found');
    return ex;
  };

  P._expertLedgerRun = function _expertLedgerRun(expert, fn) {
    if (this.activeExpert && this.activeExpert.id === expert.id) return fn(this.ledger);
    const dir = resolveExpertDir(this.rootDir, expert);
    if (!fs.existsSync(path.join(dir, 'moemem.db'))) return fn(withEmptyLedger());
    return withTempLedger(dir, fn);
  };

  function withEmptyLedger() {
    const db = openDatabase(':memory:');
    return new Ledger(db);
  }

  P.listExperts = function listExperts() {
    const experts = this.registry.experts.map((ex) => ({
      ...this._expertLedgerRun(ex, (ledger) => summarize(this.rootDir, ex, ledger)),
      active: this.registry.activeExpertId === ex.id,
    }));
    return { activeExpertId: this.registry.activeExpertId, needsOnboarding: experts.length === 0, experts };
  };

  P.listExpertSnapshots = function listExpertSnapshots(id) {
    const ex = this._findExpert(id);
    return this._expertLedgerRun(ex, (ledger) => ledger.listSnapshots());
  };

  P._saveRegistry = function _saveRegistry() { writeRegistry(this.rootDir, this.registry); };

  P._syncRootWeights = function _syncRootWeights() {
    if (!this.activeExpert) return null;
    const src = path.join(this.config.stateDir, 'memory.safetensors');
    const dst = path.join(this.rootDir, 'memory.safetensors');
    if (path.resolve(src) === path.resolve(dst) || !fs.existsSync(src)) return null;
    const tmp = dst + '.' + process.pid + '.tmp';
    fs.copyFileSync(src, tmp);
    fs.renameSync(tmp, dst);
    return dst;
  };

  P.createExpert = async function createExpert(body = {}) {
    if (this.isSleeping()) throw new ApiError(409, 'a job is already running');
    const name = typeof body.name === 'string' ? body.name.trim() : '';
    if (!name) throw new ApiError(400, 'name is required');
    if (name.length > 40) throw new ApiError(400, 'name is too long (max 40)');
    const rank = Number(body.rank ?? 256);
    if (!Number.isInteger(rank) || rank < 1 || rank > 4096) throw new ApiError(400, 'rank must be an integer between 1 and 4096');
    const initMode = body.initMode === 'zero' ? 'zero' : 'bootstrap';
    const layers = typeof body.layers === 'string' && body.layers.trim() ? body.layers.trim() : (this.config.engine?.memoryLayers || '20-35');
    parseLayerList(layers);
    if (this.registry.experts.some((x) => x.name === name)) throw new ApiError(400, 'an expert with this name already exists');

    const id = expertIdFor(name);
    const now = this.now();
    const expert = { id, name, rank, layers, initMode, createdAt: nowIso(now), updatedAt: nowIso(now) };
    const dir = resolveExpertDir(this.rootDir, expert);
    fs.mkdirSync(dir, { recursive: true });
    for (const sub of SUBDIRS) fs.mkdirSync(path.join(dir, sub), { recursive: true });

    const hidden = Number(body.hidden) || Number(this.config.engine?.hidden) || 2048;
    let buffer = null;
    let source = null;
    if (initMode === 'bootstrap') {
      const match = this.findMatchingBootstrapAsset({ layers, rank, stateDir: this.rootDir, skipSnapshot: true });
      if (match) { buffer = fs.readFileSync(match.path); source = match.path; }
      else expert.bootstrapPending = true;
    }
    if (!buffer) {
      buffer = buildZeroMemoryFile({
        layers, rank, hidden, baseModel: this.config.model,
        extra: initMode === 'bootstrap' ? { bootstrap: 'pending_train' } : {},
      });
    }
    parseSafetensors(buffer, { requireMoemem: true });
    const memoryPath = path.join(dir, 'memory.safetensors');
    const snapPath = path.join(dir, 'snapshots', 'v0.safetensors');
    fs.writeFileSync(memoryPath, buffer);
    fs.writeFileSync(snapPath, buffer);
    if (initMode === 'bootstrap' && source) fs.writeFileSync(path.join(dir, 'memory_v0_bootstrap.safetensors'), buffer);
    withTempLedger(dir, (ledger) => {
      ledger.insertSnapshot({
        version: 'v0', path: snapPath, bytes: buffer.length, createdAt: nowIso(now),
        reason: initMode === 'bootstrap' ? (source ? 'bootstrap_prior' : 'bootstrap_pending') : 'zero_init',
        note: source || null,
      }, { now });
      ledger.addEvent('expert_created', { id, name, rank, initMode }, { now });
    });

    this.registry.experts.push(expert);
    if (!this.registry.activeExpertId && this.registry.experts.length === 1) this.registry.activeExpertId = null;
    this._saveRegistry();
    let activation = null;
    if (body.activate !== false) activation = await this.activateExpert(id);
    const listed = this.listExperts().experts.find((x) => x.id === id);
    return { expert: listed, activation };
  };

  P.activateExpert = async function activateExpert(id) {
    if (this.isSleeping()) throw new ApiError(409, 'cannot switch expert while a sleep/training job is running');
    const target = this._findExpert(id);
    if (!(this.activeExpert && this.activeExpert.id === id)) {
      this._unbindExpert();
      this._bindExpert(target);
    }
    this.registry.activeExpertId = id;
    target.updatedAt = nowIso(this.now());
    this._saveRegistry();
    this._syncRootWeights();
    let reloaded = false;
    let engineRankMismatch = false;
    let warning = null;
    const engine = await fetchEngineStatus(this.config, { fetchImpl: this.fetchImpl, timeoutMs: this.engineTimeoutMs });
    if (engine.reachable && engine.enabled && engine.rank && Number(engine.rank) !== Number(target.rank)) {
      engineRankMismatch = true;
      warning = '专家 ' + target.name + ' 的 rank=' + target.rank + ' 与运行中 Strata 的 rank=' + engine.rank
        + ' 不一致，已切换账本与权重文件，但需用 rank=' + target.rank + ' 重启 Strata 后才能生效（未热加载）。';
    } else if (engine.reachable) {
      try {
        const mem = path.join(this.config.stateDir, 'memory.safetensors');
        if (fs.existsSync(mem)) {
          await reloadEngine(this.config, { path: mem, fetchImpl: this.fetchImpl, timeoutMs: 15000 });
          reloaded = true;
        }
      } catch (error) { warning = 'engine reload failed: ' + error.message; }
    }
    this.ledger.addEvent('expert_activated', { id, reloaded, engineRankMismatch });
    return { activeExpertId: id, reloaded, engineRankMismatch, warning };
  };

  P.deleteExpert = async function deleteExpert(id) {
    if (this.isSleeping()) throw new ApiError(409, 'cannot delete an expert while a job is running');
    const target = this._findExpert(id);
    const dir = resolveExpertDir(this.rootDir, target);
    const wasActive = this.registry.activeExpertId === id;
    if (wasActive) this._unbindExpert();
    this.registry.experts = this.registry.experts.filter((x) => x.id !== id);
    let removedFiles = false;
    const expertsRoot = path.join(this.rootDir, 'experts') + path.sep;
    // Never delete legacy data (dataDir === root): the expert is only unregistered.
    if (!target.dataDir && path.resolve(dir).startsWith(expertsRoot)) {
      fs.rmSync(dir, { recursive: true, force: true });
      removedFiles = true;
    }
    let nextId = null;
    if (wasActive) {
      const next = this.registry.experts[0] || null;
      nextId = next ? next.id : null;
      this.registry.activeExpertId = nextId;
      this._bindExpert(next);
    }
    this._saveRegistry();
    if (wasActive && nextId) this._syncRootWeights();
    return { deleted: id, removedFiles, activeExpertId: this.registry.activeExpertId, needsOnboarding: this.registry.experts.length === 0 };
  };

  P.rollbackExpert = async function rollbackExpert(id, version) {
    if (typeof version !== 'string' || !version) throw new ApiError(400, 'version is required');
    this._findExpert(id);
    if (!(this.activeExpert && this.activeExpert.id === id)) await this.activateExpert(id);
    const res = await this.rollbackSnapshot(version);
    this._syncRootWeights();
    return res;
  };

  P.exportExpertSnapshot = function exportExpertSnapshot(id, version) {
    const ex = this._findExpert(id);
    const dir = resolveExpertDir(this.rootDir, ex);
    const snap = this._expertLedgerRun(ex, (ledger) => (version ? ledger.getSnapshot(String(version), { withLedger: false }) : ledger.listSnapshots()[0]));
    if (!snap) throw new ApiError(404, 'snapshot not found');
    const source = snap.path && fs.existsSync(snap.path) ? snap.path : path.join(dir, 'snapshots', snap.version + '.safetensors');
    if (!fs.existsSync(source)) throw new ApiError(404, 'snapshot file is missing on disk');
    const settings = normalizeBackupSettings(this.activeExpert && this.activeExpert.id === id ? this.config.backup : {}, { stateDir: dir });
    const dest = uniqueFilePath(settings.dir, renderBackupName(
      this.config.backup?.namePattern,
      { expert: ex.name, expertId: ex.id, version: snap.version, rank: ex.rank }, this.now(),
    ));
    fs.mkdirSync(settings.dir, { recursive: true });
    fs.copyFileSync(source, dest);
    return { path: dest, name: path.basename(dest), version: snap.version };
  };
}
