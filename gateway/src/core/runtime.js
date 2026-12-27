/**
 * MoememRuntime: ties the ledger, scheduler, trainer, engine and backups
 * together. No DSH imports — src/index.js is a thin adapter around this.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const GATEWAY_ASSETS_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../assets');
import {
  validateConfig, mergeConfig, defaultConfig, readConfigFile, writeConfigFile, expandHome,
} from './config.js';
import { openDatabase, closeDatabase } from './db.js';
import { Ledger, nowIso, versionNumber, formatVersion } from './ledger.js';
import { ApiError, isApiError } from './errors.js';
import { mergeDigest } from './digest-merge.js';
import { Scheduler } from './scheduler.js';
import { TrainerRunner } from './trainer.js';
import { fetchEngineStatus, reloadEngine } from './engine.js';
import {
  createBackup, maybeDailyBackup, normalizeBackupSettings, validateBackupSettings, listBackups,
} from './backup.js';
import { installExpertMethods, initRegistry } from './experts.js';
import { parseSafetensors, validateLedgerExport, MOEMEM_FORMAT, zeroSafetensorsFile } from './safetensors.js';

function toIsoOrNull(ms) {
  return Number.isFinite(ms) && ms > 0 ? new Date(ms).toISOString() : null;
}

/** Extract plain text from a DSH content field (string or ContentBlock[]). */
export function extractContentText(content) {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  const parts = [];
  for (const block of content) {
    if (!block || typeof block !== 'object') continue;
    if (block.type === 'text' && typeof block.text === 'string') parts.push(block.text);
  }
  return parts.join('\n');
}

function safeReadConfig(file) {
  try {
    return readConfigFile(file);
  } catch {
    return {};
  }
}

export class MoememRuntime {
  /**
   * @param {object} [options]
   * @param {object} [options.config] plugin row config (from cordis)
   * @param {() => number} [options.now]
   * @param {Function} [options.spawnImpl]
   * @param {Function} [options.fetchImpl]
   * @param {object} [options.logger]
   * @param {boolean} [options.timers] enable scheduler/backup timers (default true)
   * @param {number} [options.schedulerTickMs]
   * @param {number} [options.engineTimeoutMs]
   */
  constructor(options = {}) {
    this.options = options;
    this.now = options.now || (() => Date.now());
    this.fetchImpl = options.fetchImpl || globalThis.fetch;
    this.spawnImpl = options.spawnImpl;
    this.logger = options.logger || null;
    this.timersEnabled = options.timers !== false;
    this.engineTimeoutMs = options.engineTimeoutMs ?? 1200;
    this.configErrors = [];
    this.pipelineActive = false;
    this.activePipeline = null;
    this.lastError = null;
    this.lastWarning = null;
    this.engineStatus = null;
    this.backupTimer = null;

    // Resolve effective config: defaults <- plugin row config <- config file.
    const pluginValidation = validateConfig(options.config ?? {});
    let base = pluginValidation.ok ? pluginValidation.config : defaultConfig();
    if (!pluginValidation.ok) this.configErrors.push(...pluginValidation.errors);
    const configPath = path.join(base.stateDir, 'config.json');
    const fileConfig = safeReadConfig(configPath);
    if (fileConfig && Object.keys(fileConfig).length > 0) {
      const candidate = validateConfig(mergeConfig(base, fileConfig));
      if (candidate.ok) {
        base = candidate.config;
      } else {
        this.configErrors.push(...candidate.errors);
        const fallback = validateConfig(mergeConfig(defaultConfig(), fileConfig));
        if (fallback.ok) base = fallback.config;
      }
    }
    if (!base.apiKey && process.env.STRATA_API_KEY) base.apiKey = process.env.STRATA_API_KEY;
    this.config = base;
    this.rootDir = base.stateDir;
    this.configPath = path.join(this.rootDir, 'config.json');
    fs.mkdirSync(this.rootDir, { recursive: true });
    this.registry = initRegistry(this.rootDir, {
      autoDefault: options.autoDefaultExpert === true,
      rank: this.config.engine?.memoryRank,
      layers: this.config.engine?.memoryLayers,
    });
    const active = this.registry.experts.find((x) => x.id === this.registry.activeExpertId) || null;
    this.activeExpert = null;
    this._bindExpert(active);
    this._writeRecallMode(this.config.recallMode);
    this._sleepWaiters = new Set();
    // Auto-initialize v0 bootstrap prior ONLY when memory store is brand new.
    if (options.autoInitBootstrap !== false) {
      try {
        this.initBootstrapIfEmpty();
      } catch (error) {
        this.logger?.warn?.(`[moemem] bootstrap init skipped: ${error.message}`);
      }
    }
  }

  // ---------------------------------------------------------------- lifecycle

  start() {
    this._started = true;
    if (!this.timersEnabled) return;
    this.scheduler.start();
    if (!this.backupTimer) {
      this.backupTimer = setInterval(() => {
        try {
          maybeDailyBackup({
            stateDir: this.config.stateDir,
            db: this.db,
            settings: this.config.backup,
            ledger: this.ledger,
            now: this.now(),
            naming: this._backupNaming(),
          });
        } catch (error) {
          this.logger?.warn?.(`[moemem] daily backup failed: ${error.message}`);
        }
      }, 60 * 60 * 1000);
      if (typeof this.backupTimer.unref === 'function') this.backupTimer.unref();
    }
  }

  dispose() {
    this.scheduler.stop();
    if (this.backupTimer) clearInterval(this.backupTimer);
    this.backupTimer = null;
    closeDatabase(this.db);
  }

  // ------------------------------------------------------------------ capture

  isIncognitoFor(sessionId) {
    if (this.incognito) return true;
    return Boolean(sessionId) && this.incognitoSessions.has(String(sessionId));
  }

  /**
   * Handle a DSH session event. Returns true when a turn was stored.
   */
  captureSessionEvent(session, event) {
    if (!this.config.captureEnabled) return false;
    if (this.paused) return false;
    const sessionId = session?.id ?? session?.sessionId ?? null;
    if (this.isIncognitoFor(sessionId)) return false;
    if (!event || typeof event !== 'object') return false;
    let role;
    let text;
    if (event.type === 'user/message') {
      role = 'user';
      text = extractContentText(event.data?.content);
    } else if (event.type === 'assistant/message') {
      role = 'assistant';
      const message = event.data?.message ?? event.data;
      text = extractContentText(message?.content);
    } else {
      return false;
    }
    let content = text.trim();
    if (!content) return false;
    const maxChars = Math.max(100, Number(this.config.maxTurnChars) || 4000);
    if (content.length > maxChars) content = content.slice(0, maxChars);
    const eventTime = typeof event.time === 'number' && Number.isFinite(event.time) ? event.time : this.now();
    this.ledger.addTurn({
      sessionId: sessionId === null ? null : String(sessionId),
      role,
      content,
      createdAt: nowIso(eventTime),
    });
    this.scheduler.onActivity(this.now());
    this.ledger.pruneTurns(this.config.maxStoredTurns);
    return true;
  }

  // ------------------------------------------------------------------- status

  async getStatus() {
    const config = this.config;
    let engine;
    try {
      engine = await fetchEngineStatus(config, { fetchImpl: this.fetchImpl, timeoutMs: this.engineTimeoutMs });
    } catch (error) {
      engine = { ok: false, reachable: false, enabled: false, error: error.message };
    }
    this.engineStatus = engine;

    const now = this.now();
    const counts = this.ledger.countMemories();
    const snapshots = this.ledger.listSnapshots();
    const latest = snapshots[0] || null;
    let sizeBytes = null;
    try {
      sizeBytes = fs.statSync(path.join(config.stateDir, 'memory.safetensors')).size;
    } catch { /* not trained yet */ }
    const jobState = this.trainer.getState();
    const active = Boolean(this.trainer.isActive() || this.pipelineActive);
    const jobMode = jobState.mode || (this.pipelineActive ? 'digest' : null);
    const sleepPhase = active ? (jobState.phase || (jobMode === 'train' ? 'train' : 'digest')) : null;
    let state = 'ready';
    if (active) state = (jobState.phase === 'digest' || jobMode === 'digest') ? 'digesting' : 'training';
    else if (this.paused) state = 'paused';
    else if (this.lastError) state = 'error';

    return {
      ok: true,
      enabled: config.enabled,
      paused: this.paused,
      incognito: this.incognito,
      incognitoSessions: [...this.incognitoSessions],
      state,
      sleeping: active,
      sleepPhase,
      perRequestToggle: Boolean(engine.perRequestToggle),
      engine: {
        ok: Boolean(engine.ok),
        reachable: Boolean(engine.reachable),
        enabled: Boolean(engine.enabled),
        version: engine.version ?? null,
        layers: engine.layers ?? null,
        rank: engine.rank ?? null,
        hidden: engine.hidden ?? null,
        bytes: engine.bytes ?? null,
        capture: engine.capture ?? null,
        perRequestToggle: Boolean(engine.perRequestToggle),
        reqEnabled: engine.reqEnabled ?? null,
        error: engine.error ?? null,
      },
      ledger: counts,
      job: {
        active,
        phase: jobState.phase || sleepPhase,
        progress: jobState.progress,
        message: jobState.message,
        id: jobState.id,
        mode: jobMode,
        startedAt: jobState.startedAt,
        error: jobState.error,
        cancelled: jobState.cancelled,
      },
      frequency: config.frequency,
      writeMode: config.writeMode,
      recallMode: config.recallMode || 'context_fallback',
      sleepPolicy: config.sleepPolicy || 'reject',
      sleepRejectMessage: config.sleepRejectMessage,
      sleepQueueTimeoutMs: config.sleepQueueTimeoutMs,
      capturePolicy: config.capturePolicy || 'all',
      refineAgentTurns: Boolean(config.refineAgentTurns),
      activeExpertId: this.activeExpert ? this.activeExpert.id : null,
      activeExpert: this.activeExpert ? { id: this.activeExpert.id, name: this.activeExpert.name, rank: this.activeExpert.rank, initMode: this.activeExpert.initMode } : null,
      expertCount: this.registry.experts.length,
      needsOnboarding: this.registry.experts.length === 0,
      bootstrap: this.getBootstrapStatus(),
      warning: this.lastWarning,
      lastConsolidation: this.ledger.getSetting('lastDigestAt', null),
      nextIdleAt: toIsoOrNull(this.scheduler.nextIdleAt(now)),
      nextScheduledAt: toIsoOrNull(this.scheduler.nextScheduledAt(now)),
      pendingTurns: this.ledger.countUncapturedTurns(),
      version: latest ? latest.version : null,
      initialized: Boolean(latest) || sizeBytes !== null,
      sizeBytes,
      lastError: this.lastError,
      lastJob: this.ledger.getSetting('lastJobResult', null),
      backup: { ...normalizeBackupSettings(config.backup, config) },
      configErrors: this.configErrors,
      now: nowIso(now),
    };
  }

  // ------------------------------------------------------------------ helpers

  _setError(stage, message, extra = {}) {
    const at = nowIso(this.now());
    this.lastError = { stage, message: String(message ?? 'error'), at, ...extra };
    this.ledger.setSetting('lastError', this.lastError);
    this.ledger.addEvent('job_failed', { stage, error: this.lastError.message, ...extra });
  }

  _clearError() {
    if (this.lastError !== null) {
      this.lastError = null;
      this.ledger.setSetting('lastError', null);
    }
  }

  _asApiError(error) {
    if (isApiError(error)) return error;
    return new ApiError(400, error?.message || String(error));
  }

  // -------------------------------------------------------------------- jobs

  _schedulerStart(trigger) {
    if (this.pipelineActive || this.trainer.isActive()) return false;
    if (!this.config.enabled) return false;
    if (this.ledger.countUncapturedTurns() === 0) return false;
    try {
      this.startConsolidation(trigger);
      return true;
    } catch (error) {
      this.logger?.warn?.(`[moemem] failed to start ${trigger} consolidation: ${error.message}`);
      return false;
    }
  }

  /**
   * Start digest (+ train according to writeMode) and resolve when finished.
   * Throws synchronously (ApiError) when a job is already running or there is
   * nothing to digest.
   */
  startConsolidation(trigger = 'manual') {
    if (!this.config.enabled) throw new ApiError(400, 'moemem is disabled');
    if (this.pipelineActive || this.trainer.isActive()) throw new ApiError(409, 'a job is already running');
    if (this.ledger.countUncapturedTurns() === 0) throw new ApiError(400, 'no pending turns to consolidate');
    // Ebbinghaus decay runs before every sleep consolidation (spec §4.3.1).
    try {
      this.ledger.decayMemories({ now: this.now() });
    } catch (error) {
      this.logger?.warn?.(`[moemem] memory decay failed: ${error.message}`);
    }
    this.pipelineActive = true;
    this.lastError = null;
    const sleepStartedAt = this.now();
    this.ledger.addEvent('sleep_started', { trigger, startedAt: nowIso(sleepStartedAt) }, { now: sleepStartedAt });
    const run = this._runPipeline(trigger, sleepStartedAt).finally(() => {
      this.pipelineActive = false;
      this._notifySleepEnded();
      this._drainTrainQueue();
    });
    this.activePipeline = run;
    return run;
  }

  async _runPipeline(trigger, sleepStartedAt = this.now()) {
    try {
      const turnIds = this.ledger.uncapturedTurns(this.config.maxTurnsPerDigest || 500).map((turn) => turn.id);
      const digestRes = await this.trainer.run('digest');
      if (digestRes.cancelled) {
        this.ledger.addEvent('digest_cancelled', { jobId: digestRes.jobId, trigger });
        this._setError('digest', 'digest cancelled', { jobId: digestRes.jobId, cancelled: true });
        return { ok: false, cancelled: true, stage: 'digest' };
      }
      if (!digestRes.ok) {
        this._setError('digest', digestRes.error || 'digest failed', { jobId: digestRes.jobId });
        return { ok: false, stage: 'digest', error: digestRes.error };
      }

      const now = this.now();
      const digestPayload = digestRes.result?.digest ?? { items: [], notes: '' };
      let merged;
      try {
        merged = mergeDigest(this.ledger, digestPayload, {
          writeMode: this.config.writeMode,
          jobId: digestRes.jobId,
          now,
        });
      } catch (error) {
        this._setError('digest_merge', error.message, { jobId: digestRes.jobId });
        return { ok: false, stage: 'digest_merge', error: error.message };
      }
      this.ledger.markTurnsCapturedByIds(turnIds, digestRes.jobId);
      this.ledger.setSetting('lastDigestAt', nowIso(now));
      this.ledger.setSetting('lastJobResult', {
        ok: true, stage: 'digest', at: nowIso(now), jobId: digestRes.jobId, trigger,
        added: merged.added.length, updated: merged.updated.length,
        reinforced: merged.reinforced?.length ?? 0, consolidated: merged.consolidated?.length ?? 0,
        discarded: merged.discarded.length, pending: merged.pending, internalized: merged.internalized,
      });
      this.ledger.addEvent('digest_done', {
        jobId: digestRes.jobId, trigger, added: merged.added.length, updated: merged.updated.length,
        reinforced: merged.reinforced?.length ?? 0, consolidated: merged.consolidated?.length ?? 0,
        discarded: merged.discarded.length, pending: merged.pending, internalized: merged.internalized,
      }, { now });
      this._clearError();

      let trainRes = null;
      // Reinforce/consolidate also produce unconsolidated memories even when
      // no new internalized item was added, so gate on the ledger state.
      if (this.config.writeMode !== 'confirm'
        && this.ledger.trainableMemories().some((memory) => !memory.consolidated)) {
        trainRes = await this._runTrain();
      }
      const finishedAt = this.now();
      this.ledger.addEvent('sleep_finished', {
        trigger,
        startedAt: nowIso(sleepStartedAt),
        finishedAt: nowIso(finishedAt),
        durationMs: Math.max(0, finishedAt - sleepStartedAt),
        ok: trainRes ? Boolean(trainRes.ok) : true,
        version: trainRes?.version ?? null,
        reason: trainRes ? 'digest+train' : 'digest',
      }, { now: finishedAt });
      return {
        ok: trainRes ? trainRes.ok : true,
        digest: {
          jobId: digestRes.jobId,
          added: merged.added.length,
          updated: merged.updated.length,
          reinforced: merged.reinforced?.length ?? 0,
          consolidated: merged.consolidated?.length ?? 0,
          discarded: merged.discarded.length,
          pending: merged.pending,
          internalized: merged.internalized,
        },
        train: trainRes,
      };
    } catch (error) {
      this._setError('pipeline', error.message);
      return { ok: false, stage: 'pipeline', error: error.message };
    }
  }

  /** Start a train-only job (used by confirmation). Throws when busy/empty. */
  runTrainOnly() {
    if (!this.config.enabled) throw new ApiError(400, 'moemem is disabled');
    if (this.pipelineActive || this.trainer.isActive()) throw new ApiError(409, 'a job is already running');
    if (!this.ledger.trainableMemories().some((memory) => !memory.consolidated)) {
      throw new ApiError(400, 'no internalized memories to train');
    }
    this.pipelineActive = true;
    this.lastError = null;
    const sleepStartedAt = this.now();
    this.ledger.addEvent('sleep_started', { trigger: 'train_only', startedAt: nowIso(sleepStartedAt) }, { now: sleepStartedAt });
    const run = this._runTrain().then((res) => {
      const finishedAt = this.now();
      this.ledger.addEvent('sleep_finished', {
        trigger: 'train_only',
        startedAt: nowIso(sleepStartedAt),
        finishedAt: nowIso(finishedAt),
        durationMs: Math.max(0, finishedAt - sleepStartedAt),
        ok: Boolean(res?.ok),
        version: res?.version ?? null,
        reason: 'train',
      }, { now: finishedAt });
      return res;
    }).finally(() => {
      this.pipelineActive = false;
      this._notifySleepEnded();
      this._drainTrainQueue();
    });
    this.activePipeline = run;
    return run;
  }

  async _runTrain() {
    const fallbackIds = this.ledger.trainableMemories().map((memory) => memory.id);
    let res;
    try {
      res = await this.trainer.run('train');
    } catch (error) {
      this._setError('train', error.message);
      return { ok: false, stage: 'train', error: error.message };
    }
    if (res.cancelled) {
      this.ledger.addEvent('train_cancelled', { jobId: res.jobId });
      this._setError('train', 'train cancelled', { jobId: res.jobId, cancelled: true });
      return { ok: false, cancelled: true, stage: 'train' };
    }
    if (!res.ok) {
      this._setError('train', res.error || 'train failed', { jobId: res.jobId });
      return { ok: false, stage: 'train', error: res.error };
    }
    try {
      const result = res.result || {};
      const trainedIds = Array.isArray(result.trained_memory_ids)
        ? result.trained_memory_ids.filter((id) => typeof id === 'string')
        : fallbackIds;
      const finalized = await this._finalizeTrain(res, trainedIds);
      return { ok: true, ...finalized };
    } catch (error) {
      this._setError('train_finalize', error.message, { jobId: res.jobId });
      return { ok: false, stage: 'train_finalize', error: error.message };
    }
  }

  async _finalizeTrain(res, trainedIds) {
    const now = this.now();
    const stateDir = this.config.stateDir;
    const result = res.result || {};
    const metrics = result.metrics && typeof result.metrics === 'object' ? result.metrics : {};
    const version = /^v\d+$/.test(String(result.version ?? '')) ? String(result.version) : this.ledger.nextVersion();
    const accuracy = Number(metrics.heldout_accuracy);
    const hasAccuracy = metrics.heldout_accuracy !== null && metrics.heldout_accuracy !== undefined && Number.isFinite(accuracy);
    const badWeightThreshold = 0.70;
    if (hasAccuracy && accuracy < badWeightThreshold) {
      const memoryPath = path.join(stateDir, 'memory.safetensors');
      const previous = this.ledger.listSnapshots()[0] || null;
      let restoredVersion = null;
      let restored = false;
      if (previous) {
        const source = previous.path && fs.existsSync(previous.path)
          ? previous.path
          : path.join(stateDir, 'snapshots', `${previous.version}.safetensors`);
        if (fs.existsSync(source)) {
          fs.copyFileSync(source, memoryPath);
          restored = true;
          restoredVersion = previous.version;
        }
      }
      let reloaded = false;
      let reloadError = null;
      if (restored) {
        try {
          await reloadEngine(this.config, { path: memoryPath, fetchImpl: this.fetchImpl, timeoutMs: 15000 });
          reloaded = true;
        } catch (error) {
          reloadError = error.message;
        }
      }
      const pct = (accuracy * 100).toFixed(1);
      const warning = restored
        ? `rejected trained weights ${version}: heldout accuracy ${pct}% is below ${Math.round(badWeightThreshold * 100)}%; kept previous healthy ${restoredVersion}`
        : `rejected trained weights ${version}: heldout accuracy ${pct}% is below ${Math.round(badWeightThreshold * 100)}%; no previous healthy snapshot available`;
      this.lastWarning = warning;
      this.ledger.setSetting('lastWarning', warning);
      this.ledger.setSetting('lastJobResult', {
        ok: false, stage: 'train_rejected', at: nowIso(now), jobId: res.jobId, version,
        accuracy, threshold: badWeightThreshold, restoredVersion, restored, reloaded, warning,
      });
      this.ledger.addEvent('train_rejected', {
        jobId: res.jobId, version, accuracy, threshold: badWeightThreshold,
        restoredVersion, restored, reloaded, reloadError, warning,
      }, { now });
      this.logger?.warn?.(`[moemem] ${warning}`);
      return {
        ok: false, rejected: true, badWeights: true, stage: 'train_rejected',
        error: warning, warning, version, restoredVersion, restored, reloaded, reloadError,
        metrics, jobId: res.jobId,
      };
    }
    const output = typeof result.output === 'string' && result.output ? result.output : path.join(stateDir, 'memory.safetensors');
    const snapshotDir = path.join(stateDir, 'snapshots');
    fs.mkdirSync(snapshotDir, { recursive: true });
    const snapshotPath = path.join(snapshotDir, `${version}.safetensors`);
    if (path.resolve(output) !== path.resolve(snapshotPath)) {
      try {
        fs.copyFileSync(output, snapshotPath);
      } catch (error) {
        throw new Error(`cannot copy trainer output ${output}: ${error.message}`);
      }
    }
    const bytes = fs.statSync(snapshotPath).size;
    parseSafetensors(fs.readFileSync(snapshotPath), { requireMoemem: true });

    this.ledger.markConsolidated(trainedIds, { now });
    this.ledger.setMemoriesVersion(trainedIds, version, { now });
    const ledgerExport = this.ledger.exportLedger(version, { now });
    fs.writeFileSync(path.join(snapshotDir, `${version}.json`), `${JSON.stringify(ledgerExport, null, 2)}\n`);
    const warning = typeof result.warning === 'string' && result.warning
      ? result.warning
      : (result.passed === false ? 'post-train heldout evaluation passed below threshold' : null);
    this.ledger.insertSnapshot({
      version,
      path: snapshotPath,
      bytes,
      createdAt: nowIso(now),
      reason: 'train',
      metrics: result.metrics ?? null,
      ledger: ledgerExport,
    }, { now });
    this._clearError();
    this.lastWarning = warning;
    this.ledger.setSetting('lastWarning', warning);
    if (warning) this.ledger.addEvent('train_warning', { jobId: res.jobId, version, warning }, { now });
    this.ledger.setSetting('lastJobResult', {
      ok: true, stage: 'train', at: nowIso(now), jobId: res.jobId, version, bytes,
      metrics: result.metrics ?? null, reloaded: result.reloaded ?? null, warning,
    });
    this.ledger.addEvent('train_done', {
      jobId: res.jobId, version, bytes, memories: trainedIds.length, reloaded: result.reloaded ?? null,
    }, { now });
    return { version, bytes, snapshotPath, metrics: result.metrics ?? null, jobId: res.jobId, warning };
  }

  _writeRecallMode(mode) {
    const allowed = ['weight_only', 'hybrid', 'context_fallback'];
    const value = allowed.includes(mode) ? mode : 'context_fallback';
    const file = path.join(this.rootDir, 'recall_mode');
    const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
    try {
      fs.writeFileSync(tmp, `${value}\n`, 'utf8');
      fs.renameSync(tmp, file);
    } catch (error) {
      this.logger?.warn?.(`[moemem] cannot write recall_mode: ${error.message}`);
      try { fs.rmSync(tmp, { force: true }); } catch { /* ignore */ }
    }
  }

  /**
   * Reload the engine weights that match a recall mode:
   * context_fallback => all-zero moemem snapshot (context only),
   * weight_only / hybrid => stateDir/memory.safetensors.
   */
  async applyRecallModeWeights(mode) {
    const memoryPath = path.join(this.config.stateDir, 'memory.safetensors');
    let targetPath = memoryPath;
    if (mode === 'context_fallback') {
      if (!fs.existsSync(memoryPath)) return { ok: true, reloaded: false, path: null };
      targetPath = path.join(this.config.stateDir, 'zero_memory.safetensors');
      try {
        zeroSafetensorsFile(memoryPath, targetPath);
      } catch (error) {
        const warning = `zero weights not written: ${error.message}`;
        this.lastWarning = warning;
        this.ledger.setSetting('lastWarning', warning);
        this.ledger.addEvent('recall_weights_reload_failed', { recallMode: mode, error: warning });
        return { ok: false, reloaded: false, error: warning, path: targetPath };
      }
    } else if (!fs.existsSync(targetPath)) {
      return { ok: true, reloaded: false, path: null };
    }
    try {
      await reloadEngine(this.config, { path: targetPath, fetchImpl: this.fetchImpl, timeoutMs: 15000 });
      this.ledger.addEvent('recall_weights_reloaded', { recallMode: mode, path: targetPath });
      return { ok: true, reloaded: true, path: targetPath };
    } catch (error) {
      const warning = error.message;
      this.lastWarning = warning;
      this.ledger.setSetting('lastWarning', warning);
      this.ledger.addEvent('recall_weights_reload_failed', { recallMode: mode, error: warning });
      return { ok: false, reloaded: false, error: warning, path: targetPath };
    }
  }

  _queueTrain() {
    if (this.pipelineActive || this.trainer.isActive()) {
      this.ledger.setSetting('trainQueued', true);
      return;
    }
    if (!this.config.enabled) return;
    if (!this.ledger.hasDirtyMemories()) return;
    if (this.ledger.trainableMemories().length === 0) return;
    try {
      this.runTrainOnly();
    } catch (error) {
      if (isApiError(error) && error.status === 409) this.ledger.setSetting('trainQueued', true);
      else this.logger?.warn?.(`[moemem] queued train failed to start: ${error.message}`);
    }
  }

  _drainTrainQueue() {
    if (this.pipelineActive || this.trainer.isActive()) return;
    if (!this.ledger.getSetting('trainQueued', false)) return;
    this.ledger.setSetting('trainQueued', false);
    if (!this.config.enabled) return;
    if (!this.ledger.hasDirtyMemories()) return;
    if (this.ledger.trainableMemories().length === 0) return;
    try {
      this.runTrainOnly();
    } catch (error) {
      if (isApiError(error) && error.status === 409) this.ledger.setSetting('trainQueued', true);
    }
  }

  // ---------------------------------------------------------------- memories

  saveMemory(body) {
    if (!body || typeof body !== 'object' || Array.isArray(body)) throw new ApiError(400, 'body must be an object');
    const now = this.now();
    const id = typeof body.id === 'string' && body.id.trim() ? body.id.trim() : null;
    const existing = id ? this.ledger.getMemory(id) : null;
    try {
      if (existing) {
        const patch = {};
        for (const key of ['summary', 'detail', 'category', 'status', 'pinned', 'queries', 'sensitive',
          'importance', 'mentions', 'strength', 'entities', 'consolidated', 'sourceIds']) {
          if (body[key] !== undefined) patch[key] = body[key];
        }
        if (patch.status === 'pinned') {
          patch.status = 'internalized';
          patch.pinned = true;
        }
        const memory = this.ledger.updateMemory(existing.id, patch, { now });
        this.ledger.addEvent('memory_updated', { id: memory.id }, { now });
        if (memory.storedStatus === 'internalized') this._queueTrain();
        return memory;
      }
      if (typeof body.summary !== 'string' || !body.summary.trim()) throw new ApiError(400, 'summary is required');
      if (body.id !== undefined && id === null) throw new ApiError(400, 'id must be a non-empty string');
      const memory = this.ledger.createMemory({
        id: id || undefined,
        summary: body.summary,
        detail: body.detail ?? '',
        category: body.category ?? '待消化队列',
        status: body.status ?? 'internalized',
        pinned: body.pinned,
        sensitive: body.sensitive,
        queries: body.queries,
        importance: body.importance,
        mentions: body.mentions,
        strength: body.strength,
        entities: body.entities,
        consolidated: body.consolidated,
        sourceIds: body.sourceIds,
      }, { now });
      this.ledger.addEvent('memory_added', { id: memory.id, status: memory.status }, { now });
      if (memory.storedStatus === 'internalized') this._queueTrain();
      return memory;
    } catch (error) {
      throw this._asApiError(error);
    }
  }

  pinMemory(id, pinned) {
    if (typeof pinned !== 'boolean') throw new ApiError(400, 'pinned must be a boolean');
    const memory = this.ledger.setPinned(id, pinned, { now: this.now() });
    if (!memory) throw new ApiError(404, 'memory not found');
    this.ledger.addEvent(pinned ? 'memory_pinned' : 'memory_unpinned', { id: memory.id });
    if (pinned && memory.storedStatus === 'internalized') this._queueTrain();
    return memory;
  }

  forgetMemory(id) {
    const existing = this.ledger.getMemory(id);
    if (!existing) throw new ApiError(404, 'memory not found');
    this.ledger.deleteMemory(id);
    this.ledger.addEvent('memory_forgotten', { id });
    return { id };
  }

  confirmMemory(id) {
    const memory = this.ledger.confirmMemory(id, { now: this.now() });
    if (!memory) throw new ApiError(404, 'memory not found');
    this.ledger.addEvent('memory_confirmed', { id: memory.id });
    this._queueTrain();
    return memory;
  }

  rejectMemory(id) {
    const existing = this.ledger.getMemory(id);
    if (!existing) throw new ApiError(404, 'memory not found');
    this.ledger.deleteMemory(id);
    this.ledger.addEvent('memory_rejected', { id });
    return { id };
  }

  // ----------------------------------------------------------------- actions

  setPaused(paused) {
    if (typeof paused !== 'boolean') throw new ApiError(400, 'paused must be a boolean');
    this.paused = paused;
    this.ledger.setSetting('paused', paused);
    this.ledger.addEvent(paused ? 'paused' : 'resumed');
    if (!paused) this.scheduler.tick().catch(() => {});
    return { paused };
  }

  setIncognito(incognito, sessionId) {
    if (typeof incognito !== 'boolean') throw new ApiError(400, 'incognito must be a boolean');
    if (sessionId !== undefined && sessionId !== null && String(sessionId) !== '') {
      const id = String(sessionId);
      if (incognito) this.incognitoSessions.add(id); else this.incognitoSessions.delete(id);
      this.ledger.setSetting('incognitoSessions', [...this.incognitoSessions]);
      this.ledger.addEvent(incognito ? 'session_incognito_on' : 'session_incognito_off', { sessionId: id });
    } else {
      this.incognito = incognito;
      this.ledger.setSetting('incognito', incognito);
      this.ledger.addEvent(incognito ? 'incognito_on' : 'incognito_off');
    }
    return { incognito: this.incognito, incognitoSessions: [...this.incognitoSessions] };
  }

  cancelJob() {
    const cancelled = this.trainer.cancel();
    if (cancelled) this.ledger.addEvent('cancel_requested');
    return { cancelled };
  }

  async reloadMemory() {
    const memoryPath = path.join(this.config.stateDir, 'memory.safetensors');
    if (!fs.existsSync(memoryPath)) throw new ApiError(404, 'memory.safetensors not found; train first');
    const result = await reloadEngine(this.config, {
      path: memoryPath,
      fetchImpl: this.fetchImpl,
      timeoutMs: 15000,
    });
    this.ledger.addEvent('engine_reloaded', { path: memoryPath });
    return { reloaded: true, path: memoryPath, response: result.response ?? null };
  }

  // --------------------------------------------------------------- snapshots

  _snapshotFilePath(version) {
    return path.join(this.config.stateDir, 'snapshots', `${version}.safetensors`);
  }

  listSnapshots() {
    return this.ledger.listSnapshots().map((snapshot) => ({
      ...snapshot,
      exists: fs.existsSync(snapshot.path),
      downloadUrl: `/api/moemem/snapshots/${encodeURIComponent(snapshot.version)}/download`,
    }));
  }

  exportSnapshot(version) {
    const snapshots = this.ledger.listSnapshots();
    const target = version ? this.ledger.getSnapshot(version) : (snapshots.length ? this.ledger.getSnapshot(snapshots[0].version) : null);
    if (!target) throw new ApiError(404, 'snapshot not found');
    const source = target.path && fs.existsSync(target.path) ? target.path : this._snapshotFilePath(target.version);
    if (!fs.existsSync(source)) throw new ApiError(404, 'snapshot file missing');
    const exportsDir = path.join(this.config.stateDir, 'exports');
    fs.mkdirSync(exportsDir, { recursive: true });
    const exportPath = path.join(exportsDir, `${target.version}.safetensors`);
    fs.copyFileSync(source, exportPath);
    const ledgerExport = target.ledger || this.ledger.exportLedger(target.version);
    const ledgerPath = path.join(exportsDir, `${target.version}.ledger.json`);
    fs.writeFileSync(ledgerPath, `${JSON.stringify(ledgerExport, null, 2)}\n`);
    this.ledger.addEvent('snapshot_exported', { version: target.version, path: exportPath });
    return {
      version: target.version,
      path: exportPath,
      ledgerPath,
      bytes: fs.statSync(exportPath).size,
    };
  }

  downloadSnapshot(version) {
    const target = this.ledger.getSnapshot(version);
    if (!target) throw new ApiError(404, 'snapshot not found');
    const filePath = target.path && fs.existsSync(target.path) ? target.path : this._snapshotFilePath(version);
    if (!fs.existsSync(filePath)) throw new ApiError(404, 'snapshot file missing');
    return { path: filePath, filename: `${version}.safetensors`, bytes: fs.statSync(filePath).size };
  }

  async rollbackSnapshot(version) {
    const snapshot = this.ledger.getSnapshot(version);
    if (!snapshot) throw new ApiError(404, 'snapshot not found');
    const source = snapshot.path && fs.existsSync(snapshot.path) ? snapshot.path : this._snapshotFilePath(version);
    if (!fs.existsSync(source)) throw new ApiError(404, 'snapshot file missing');
    const memoryPath = path.join(this.config.stateDir, 'memory.safetensors');
    if (path.resolve(source) !== path.resolve(memoryPath)) fs.copyFileSync(source, memoryPath);
    if (snapshot.ledger && Array.isArray(snapshot.ledger.memories)) {
      this.ledger.replaceMemories(snapshot.ledger.memories, { now: this.now() });
    }
    this.ledger.addEvent('snapshot_rollback', { version });
    let reloaded = false;
    let warning = null;
    try {
      await reloadEngine(this.config, { path: memoryPath, fetchImpl: this.fetchImpl, timeoutMs: 15000 });
      reloaded = true;
    } catch (error) {
      warning = error.message;
      this.ledger.addEvent('rollback_reload_failed', { version, error: warning });
    }
    this._clearError();
    return { version, reloaded, warning };
  }

  async importSnapshot(body) {
    if (!body || typeof body !== 'object' || Array.isArray(body)) throw new ApiError(400, 'body must be an object');
    let bytes;
    let parsed;
    let ledgerImport = null;
    let note = null;

    if (typeof body.path === 'string' && body.path.trim()) {
      const source = expandHome(body.path.trim());
      let stat;
      try {
        stat = fs.statSync(source);
      } catch {
        throw new ApiError(404, `file not found: ${source}`);
      }
      if (!stat.isFile()) throw new ApiError(400, 'path must be a file');
      bytes = fs.readFileSync(source);
      parsed = parseSafetensors(bytes, { requireMoemem: true });
      note = source;
      let ledgerPath = typeof body.ledgerPath === 'string' && body.ledgerPath.trim() ? expandHome(body.ledgerPath.trim()) : null;
      if (!ledgerPath) {
        const candidates = [
          source.replace(/\.safetensors$/i, '.ledger.json'),
          source.replace(/\.safetensors$/i, '.json'),
          `${source}.ledger.json`,
        ];
        for (const candidate of candidates) {
          if (candidate !== source && fs.existsSync(candidate)) { ledgerPath = candidate; break; }
        }
      }
      if (ledgerPath) {
        let text;
        try {
          text = fs.readFileSync(ledgerPath, 'utf8');
        } catch {
          throw new ApiError(400, `cannot read ledger file: ${ledgerPath}`);
        }
        let parsedLedger;
        try {
          parsedLedger = JSON.parse(text);
        } catch {
          throw new ApiError(400, 'ledger file is not valid JSON');
        }
        ledgerImport = validateLedgerExport(parsedLedger);
      }
    } else if (typeof body.dataBase64 === 'string') {
      bytes = Buffer.from(body.dataBase64, 'base64');
      parsed = parseSafetensors(bytes, { requireMoemem: true });
      note = 'base64';
    } else {
      throw new ApiError(400, 'path or dataBase64 is required');
    }

    if (body.ledger !== undefined) {
      let parsedLedger = body.ledger;
      if (typeof parsedLedger === 'string') {
        try {
          parsedLedger = JSON.parse(parsedLedger);
        } catch {
          throw new ApiError(400, 'ledger is not valid JSON');
        }
      }
      ledgerImport = validateLedgerExport(parsedLedger);
    }
    if (body.ledgerBase64 !== undefined) {
      let parsedLedger;
      try {
        parsedLedger = JSON.parse(Buffer.from(String(body.ledgerBase64), 'base64').toString('utf8'));
      } catch {
        throw new ApiError(400, 'ledgerBase64 is not valid ledger JSON');
      }
      ledgerImport = validateLedgerExport(parsedLedger);
    }

    const now = this.now();
    const version = this.ledger.nextVersion();
    const snapshotDir = path.join(this.config.stateDir, 'snapshots');
    fs.mkdirSync(snapshotDir, { recursive: true });
    const snapshotPath = path.join(snapshotDir, `${version}.safetensors`);
    fs.writeFileSync(snapshotPath, bytes);

    if (ledgerImport) this.ledger.replaceMemories(ledgerImport.memories, { now });
    const ledgerExport = this.ledger.exportLedger(version, { now });
    fs.writeFileSync(path.join(snapshotDir, `${version}.json`), `${JSON.stringify(ledgerExport, null, 2)}\n`);
    const metrics = parsed.metadata.metrics ? (() => {
      try { return JSON.parse(parsed.metadata.metrics); } catch { return parsed.metadata.metrics; }
    })() : null;
    this.ledger.insertSnapshot({
      version,
      path: snapshotPath,
      bytes: bytes.length,
      createdAt: nowIso(now),
      reason: 'import',
      metrics,
      ledger: ledgerExport,
      note,
    }, { now });
    this.ledger.addEvent('snapshot_imported', { version, bytes: bytes.length, source: note }, { now });

    let reloaded = false;
    let warning = null;
    if (body.reload === true || (body.reload === undefined && this.config.autoReload)) {
      const memoryPath = path.join(this.config.stateDir, 'memory.safetensors');
      try {
        fs.copyFileSync(snapshotPath, memoryPath);
        await reloadEngine(this.config, { path: memoryPath, fetchImpl: this.fetchImpl, timeoutMs: 15000 });
        reloaded = true;
        this.ledger.addEvent('engine_reloaded', { path: memoryPath });
      } catch (error) {
        warning = error.message;
        this.ledger.addEvent('import_reload_failed', { version, error: warning });
      }
    }
    return { version, bytes: bytes.length, path: snapshotPath, reloaded, warning };
  }

  // ------------------------------------------------------------------- config

  getConfig() {
    return structuredClone(this.config);
  }

  updateConfig(patch) {
    if (!patch || typeof patch !== 'object' || Array.isArray(patch)) throw new ApiError(400, 'config must be an object');
    if (patch.stateDir !== undefined) {
      const nextStateDir = path.resolve(expandHome(String(patch.stateDir)));
      if (nextStateDir !== path.resolve(this.rootDir)) {
        throw new ApiError(400, 'stateDir cannot be changed while the plugin is running');
      }
    }
    const candidate = validateConfig(mergeConfig(this.config, patch));
    if (!candidate.ok) {
      throw new ApiError(400, `invalid config: ${candidate.errors.join('; ')}`, { errors: candidate.errors });
    }
    const previousRecallMode = this.config.recallMode;
    writeConfigFile(this.configPath, { ...candidate.config, stateDir: this.rootDir });
    this.config = candidate.config;
    this.ledger.addEvent('config_updated', { keys: Object.keys(patch) });
    if (previousRecallMode !== this.config.recallMode) {
      this._writeRecallMode(this.config.recallMode);
      this.lastWarning = null;
      this.ledger.setSetting('lastWarning', null);
      this.ledger.addEvent('recall_mode_updated', { recallMode: this.config.recallMode });
      if (fs.existsSync(path.join(this.config.stateDir, 'memory.safetensors'))) {
        this.applyRecallModeWeights(this.config.recallMode).catch((error) => {
          this.logger?.warn?.(`[moemem] recall weight switch failed: ${error.message}`);
        });
      }
    }
    return structuredClone(this.config);
  }

  // ------------------------------------------------------------------- backup

  getBackup() {
    const settings = normalizeBackupSettings(this.config.backup, this.config);
    const backups = listBackups(settings.dir).map((item) => {
      let bytes = null;
      try { bytes = fs.statSync(item.path).size; } catch { /* ignore */ }
      return { name: item.name, date: item.date, path: item.path, bytes };
    });
    return {
      settings,
      lastBackupAt: this.ledger.getSetting('backupLastAt', null),
      backups,
    };
  }

  updateBackup(body) {
    if (!body || typeof body !== 'object' || Array.isArray(body)) throw new ApiError(400, 'body must be an object');
    const validation = validateBackupSettings(body, this.config);
    if (!validation.ok) throw new ApiError(400, `invalid backup settings: ${validation.errors.join('; ')}`, { errors: validation.errors });
    const candidate = validateConfig(mergeConfig(this.config, { backup: validation.settings }));
    if (!candidate.ok) throw new ApiError(400, `invalid config: ${candidate.errors.join('; ')}`, { errors: candidate.errors });
    writeConfigFile(this.configPath, { ...candidate.config, stateDir: this.rootDir });
    this.config = candidate.config;
    this.ledger.addEvent('backup_settings_updated', validation.settings);
    let backup = null;
    if (body.action === 'run' || body.run === true) {
      backup = createBackup({ stateDir: this.config.stateDir, db: this.db, settings: validation.settings, now: this.now(), naming: this._backupNaming() });
      this.ledger.setSetting('backupLastAt', new Date(this.now()).toISOString().slice(0, 10));
      this.ledger.addEvent('backup_created', { dir: backup.dir, files: backup.files.length, kept: backup.kept, removed: backup.removed.length });
    }
    return { ...this.getBackup(), result: backup };
  }

  // --------------------------------------------------- v4 gateway lifecycle

  /** True when the runtime is currently consolidating / training (sleeping). */
  isSleeping() {
    return Boolean(this.pipelineActive || this.trainer.isActive());
  }

  _notifySleepEnded() {
    if (!this._sleepWaiters || this._sleepWaiters.size === 0) return;
    for (const resolve of [...this._sleepWaiters]) {
      try { resolve({ woken: true, timedOut: false }); } catch { /* ignore */ }
    }
    this._sleepWaiters.clear();
  }

  /** Wait until current sleep finishes or timeoutMs elapses (`sleepPolicy === "queue"`). */
  waitForSleepEnd(timeoutMs = this.config.sleepQueueTimeoutMs || 120000) {
    if (!this.isSleeping()) return Promise.resolve({ woken: true, timedOut: false });
    const limit = Math.max(50, Number(timeoutMs) || 120000);
    return new Promise((resolve) => {
      let done = false;
      const onWake = (result) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        this._sleepWaiters.delete(onWake);
        resolve(result);
      };
      const timer = setTimeout(() => {
        if (done) return;
        done = true;
        this._sleepWaiters.delete(onWake);
        resolve({ woken: false, timedOut: true });
      }, limit);
      if (typeof timer.unref === 'function') timer.unref();
      this._sleepWaiters.add(onWake);
    });
  }

  /** Interrupt active sleep job and wake Strata (`sleepPolicy === "wake"`). */
  async wakeFromSleep({ timeoutMs = 15000 } = {}) {
    if (!this.isSleeping()) return { ok: true, wasSleeping: false };
    const now = this.now();
    this.ledger.addEvent('sleep_wake_requested', { policy: 'wake' }, { now });
    const trainerRunning = this.trainer.isActive();
    try {
      if (trainerRunning) this.trainer.cancel();
    } catch { /* ignore */ }
    const waitRes = trainerRunning ? await this.waitForSleepEnd(timeoutMs) : { woken: true, timedOut: false };
    if (this.pipelineActive && !this.trainer.isActive()) {
      this.pipelineActive = false;
      this._notifySleepEnded();
    }
    try {
      await this.reloadMemory();
    } catch { /* engine may already be up or offline in unit tests */ }
    return { ok: true, wasSleeping: true, timedOut: Boolean(waitRes.timedOut) };
  }

  /** Capture a user+assistant turn asynchronously from the proxy layer. */
  captureGatewayTurn({ sessionId = null, userText = '', assistantText = '', now = this.now() } = {}) {
    if (!this.activeExpert) return { captured: 0 };
    if (!this.config.captureEnabled || this.paused) return { captured: 0 };
    if (this.isIncognitoFor(sessionId)) return { captured: 0 };
    const maxChars = Math.max(100, Number(this.config.maxTurnChars) || 4000);
    const sid = sessionId === null || sessionId === undefined ? null : String(sessionId);
    let captured = 0;
    const u = String(userText ?? '').trim().slice(0, maxChars);
    const a = String(assistantText ?? '').trim().slice(0, maxChars);
    if (u) {
      this.ledger.addTurn({ sessionId: sid, role: 'user', content: u, createdAt: nowIso(now) }, { now });
      captured += 1;
    }
    if (a) {
      this.ledger.addTurn({ sessionId: sid, role: 'assistant', content: a, createdAt: nowIso(now + 1) }, { now });
      captured += 1;
    }
    if (captured > 0) {
      this.scheduler.onActivity(now);
      this.ledger.pruneTurns(this.config.maxStoredTurns);
    }
    return { captured };
  }

  /** Dashboard overview metrics (spec §4.4). */
  getDashboardStats() {
    const now = this.now();
    return {
      ...this.ledger.getDashboardStats({ now }),
      expertCount: this.registry.experts.length,
      activeExpert: this.activeExpert ? { id: this.activeExpert.id, name: this.activeExpert.name, rank: this.activeExpert.rank, version: this.ledger.listSnapshots()[0]?.version ?? null } : null,
      needsOnboarding: this.registry.experts.length === 0,
      sleepCount: this.ledger.countSleeps(),
      sleeping: this.isSleeping(),
      bootstrap: this.getBootstrapStatus(),
    };
  }

  // ----------------------------------------- v4 bootstrap prior (v0 白模)

  /** Normalise a layers spec (`"20-35"` or `"20,21,...,35"`) into canonical CSV. */
  _normalizeLayersSpec(spec) {
    const raw = String(spec ?? '').trim();
    if (!raw) return '';
    const nums = [];
    for (const part of raw.split(',')) {
      const token = part.trim();
      if (!token) continue;
      const m = token.match(/^(\d+)\s*-\s*(\d+)$/);
      if (m) {
        const lo = Number(m[1]);
        const hi = Number(m[2]);
        for (let i = lo; i <= hi; i += 1) nums.push(i);
      } else if (/^\d+$/.test(token)) {
        nums.push(Number(token));
      } else {
        return raw;
      }
    }
    return [...new Set(nums)].sort((a, b) => a - b).join(',');
  }

  /** Find a prebuilt memory_v0_bootstrap.safetensors whose layers/rank match config. */
  findMatchingBootstrapAsset(want = {}) {
    const stateDir = want.stateDir || this.config.stateDir;
    const candidates = [];
    if (typeof this.config.bootstrapAssetPath === 'string' && this.config.bootstrapAssetPath.trim()) {
      candidates.push(expandHome(this.config.bootstrapAssetPath.trim()));
    }
    candidates.push(path.join(stateDir, 'memory_v0_bootstrap.safetensors'));
    if (!want.skipSnapshot) candidates.push(path.join(stateDir, 'snapshots', 'v0.safetensors'));
    candidates.push(path.join(GATEWAY_ASSETS_DIR, 'memory_v0_bootstrap.safetensors'));
    if (this.config.repoDir) {
      candidates.push(path.join(expandHome(this.config.repoDir), 'gateway', 'assets', 'memory_v0_bootstrap.safetensors'));
    }
    const wantLayers = this._normalizeLayersSpec(want.layers || this.config.engine?.memoryLayers || '20-35');
    const wantRank = String(want.rank ?? this.config.engine?.memoryRank ?? 64);
    for (const candidate of candidates) {
      if (!candidate || !fs.existsSync(candidate)) continue;
      try {
        const parsed = parseSafetensors(fs.readFileSync(candidate), { requireMoemem: true });
        const layers = this._normalizeLayersSpec(parsed.metadata?.layers ?? '');
        const rank = String(parsed.metadata?.rank ?? '').trim();
        if (layers === wantLayers && rank === wantRank) {
          return { path: candidate, bytes: parsed.bytes, metadata: parsed.metadata, matchesConfig: true };
        }
      } catch { /* ignore invalid candidate */ }
    }
    return null;
  }

  getBootstrapStatus() {
    const localPath = path.join(this.config.stateDir, 'memory_v0_bootstrap.safetensors');
    const v0Snap = this.ledger.getSnapshot('v0', { withLedger: false });
    const match = this.findMatchingBootstrapAsset();
    const rank = Number(this.config.engine?.memoryRank ?? 64);
    const layers = this.config.engine?.memoryLayers || '20-35';
    return {
      ready: Boolean(match || v0Snap),
      hasLocalFile: fs.existsSync(localPath),
      hasV0Snapshot: Boolean(v0Snap),
      sourcePath: match ? match.path : (v0Snap ? v0Snap.path : null),
      matchesConfig: Boolean(match),
      replayRatio: Number(this.config.bootstrapPriorReplayRatio ?? 0.08),
      rank,
      layers,
      rankOptions: [64, 128, 256, 512, 1024],
    };
  }

  /** Initialize an empty memory store from prebuilt bootstrap prior `v0` (zero-wait). */
  initBootstrapIfEmpty() {
    if (!this.activeExpert) return { initialized: false, reason: 'no_expert' };
    const memoryPath = path.join(this.config.stateDir, 'memory.safetensors');
    if (fs.existsSync(memoryPath) || this.ledger.listSnapshots().length > 0) {
      return { initialized: false, reason: 'already_initialized' };
    }
    const match = this.findMatchingBootstrapAsset();
    if (!match) return { initialized: false, reason: 'no_matching_prebuilt' };
    return this._installBootstrapFile(match.path, { reason: 'bootstrap_prior', reload: false });
  }

  _installBootstrapFile(sourcePath, { reason = 'bootstrap_prior', reload = false } = {}) {
    const now = this.now();
    const stateDir = this.config.stateDir;
    const memoryPath = path.join(stateDir, 'memory.safetensors');
    const localBootstrap = path.join(stateDir, 'memory_v0_bootstrap.safetensors');
    const snapDir = path.join(stateDir, 'snapshots');
    fs.mkdirSync(snapDir, { recursive: true });
    const v0SnapPath = path.join(snapDir, 'v0.safetensors');
    const raw = fs.readFileSync(sourcePath);
    parseSafetensors(raw, { requireMoemem: true });
    if (path.resolve(sourcePath) !== path.resolve(localBootstrap)) fs.writeFileSync(localBootstrap, raw);
    if (path.resolve(sourcePath) !== path.resolve(v0SnapPath)) fs.writeFileSync(v0SnapPath, raw);
    if (path.resolve(sourcePath) !== path.resolve(memoryPath)) fs.writeFileSync(memoryPath, raw);
    const ledgerExport = this.ledger.exportLedger('v0', { now });
    fs.writeFileSync(path.join(snapDir, 'v0.json'), `${JSON.stringify(ledgerExport, null, 2)}\n`);
    this.ledger.insertSnapshot({
      version: 'v0',
      path: v0SnapPath,
      bytes: raw.length,
      createdAt: nowIso(now),
      reason,
      ledger: ledgerExport,
      note: sourcePath,
    }, { now });
    this.ledger.addEvent('bootstrap_initialized', { version: 'v0', sourcePath, bytes: raw.length, reason }, { now });
    return { initialized: true, version: 'v0', path: memoryPath, bytes: raw.length, sourcePath, reload };
  }

  /** Generate or install v0 bootstrap weights (`POST /api/moemem/actions/bootstrap`). */
  async generateBootstrap(body = {}) {
    if (!this.config.enabled) throw new ApiError(400, 'moemem is disabled');
    if (this.isSleeping()) throw new ApiError(409, 'a job is already running');
    let rankChanged = false;
    if (body && body.rank !== undefined && body.rank !== null && body.rank !== '') {
      const requestedRank = Number(body.rank);
      if (!Number.isInteger(requestedRank) || requestedRank < 1 || requestedRank > 4096) {
        throw new ApiError(400, 'rank must be an integer between 1 and 4096');
      }
      const prevRank = Number(this.config.engine?.memoryRank ?? 64);
      if (requestedRank !== prevRank) {
        this.updateConfig({ engine: { memoryRank: requestedRank } });
        rankChanged = true;
      }
    }
    const effectiveRank = Number(this.config.engine?.memoryRank ?? 64);
    const forceTrain = Boolean(body?.forceTrain);
    const checkEngineRankMismatch = async () => {
      try {
        const eng = await fetchEngineStatus(this.config, { fetchImpl: this.fetchImpl, timeoutMs: 3000 });
        if (eng?.ok && Number.isFinite(Number(eng.rank)) && Number(eng.rank) > 0 && Number(eng.rank) !== effectiveRank) {
          return { mismatch: true, engineRank: Number(eng.rank) };
        }
      } catch { /* engine offline */ }
      return { mismatch: false, engineRank: null };
    };
    if (!forceTrain) {
      const match = this.findMatchingBootstrapAsset();
      if (match) {
        const installed = this._installBootstrapFile(match.path, { reason: 'bootstrap_prior' });
        let reloaded = false;
        try {
          await reloadEngine(this.config, { path: installed.path, fetchImpl: this.fetchImpl, timeoutMs: 15000 });
          reloaded = true;
        } catch { /* engine offline or rank mismatch */ }
        const { mismatch: engineRankMismatch, engineRank } = await checkEngineRankMismatch();
        return { ...installed, mode: 'prebuilt', reloaded, rank: effectiveRank, rankChanged, engineRankMismatch, engineRank };
      }
    }
    // Train bootstrap_prior.jsonl via trainer bootstrap mode.
    this.pipelineActive = true;
    const sleepStartedAt = this.now();
    this.ledger.addEvent('sleep_started', { trigger: 'bootstrap', rank: effectiveRank, startedAt: nowIso(sleepStartedAt) }, { now: sleepStartedAt });
    try {
      const res = await this.trainer.run('bootstrap', { version: 'v0' });
      if (!res.ok) {
        throw new ApiError(500, res.error || 'bootstrap training failed');
      }
      const outPath = res.result?.output || path.join(this.config.stateDir, 'memory_v0_bootstrap.safetensors');
      const installed = this._installBootstrapFile(outPath, { reason: 'bootstrap_trained' });
      const finishedAt = this.now();
      this.ledger.addEvent('sleep_finished', {
        trigger: 'bootstrap', rank: effectiveRank, startedAt: nowIso(sleepStartedAt), finishedAt: nowIso(finishedAt),
        durationMs: Math.max(0, finishedAt - sleepStartedAt), ok: true, version: 'v0', reason: 'bootstrap',
      }, { now: finishedAt });
      let reloaded = false;
      try {
        await reloadEngine(this.config, { path: installed.path, fetchImpl: this.fetchImpl, timeoutMs: 15000 });
        reloaded = true;
      } catch { /* engine offline or rank mismatch */ }
      const { mismatch: engineRankMismatch, engineRank } = await checkEngineRankMismatch();
      return { ...installed, mode: 'trained', reloaded, rank: effectiveRank, rankChanged, engineRankMismatch, engineRank };
    } finally {
      this.pipelineActive = false;
      this._notifySleepEnded();
    }
  }

  /** Clear all personal memories & turns while restoring healthy v0 bootstrap weights. */
  async resetToBootstrap(body = {}) {
    if (this.isSleeping()) throw new ApiError(409, 'cannot reset while a job is running');
    const match = this.findMatchingBootstrapAsset();
    const v0Snap = this.ledger.getSnapshot('v0', { withLedger: false });
    const sourcePath = match?.path || (v0Snap?.path && fs.existsSync(v0Snap.path) ? v0Snap.path : null);
    if (!sourcePath && !body?.allowWithoutWeights) {
      throw new ApiError(404, 'no v0 bootstrap safetensors found; generate or import a bootstrap prior first');
    }
    const cleared = this.ledger.clearPersonalMemories();
    let installed = null;
    let reloaded = false;
    let warning = null;
    if (sourcePath) {
      installed = this._installBootstrapFile(sourcePath, { reason: 'reset_bootstrap' });
      try {
        await reloadEngine(this.config, { path: installed.path, fetchImpl: this.fetchImpl, timeoutMs: 15000 });
        reloaded = true;
      } catch (error) {
        warning = error.message;
      }
    }
    this._clearError();
    this.ledger.addEvent('reset_to_bootstrap', { ...cleared, version: installed ? 'v0' : null, reloaded }, { now: this.now() });
    return {
      version: installed ? 'v0' : null,
      ...cleared,
      reloaded,
      warning,
    };
  }
}

installExpertMethods(MoememRuntime);

export { MOEMEM_FORMAT, versionNumber, formatVersion };

