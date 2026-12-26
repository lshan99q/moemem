/**
 * Trainer job construction and spawning (CONTRACT.md §3.1, §4.4).
 * The trainer is spawned as `trainerPython -m moemem_trainer.pipeline --job <job>`
 * with cwd `<repoDir>/trainer` and PYTHONPATH `<repoDir>/trainer`.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawn as nodeSpawn } from 'node:child_process';
import { ApiError } from './errors.js';

export const JOB_MODES = ['digest', 'train', 'full', 'bootstrap'];
export const DEFAULT_REPLAY_K = 10;
export const DEFAULT_JOB_SETTINGS = {
  trainer: 'e2e-v3',
  generic_ratio: 0.2,
  epochs: 80,
  learning_rate: 0.001,
  max_generic_prompts: 24,
  max_queries_per_memory: 3,
  resume: false,
};

export function newJobId(now = Date.now()) {
  const date = new Date(now);
  const pad = (n) => String(n).padStart(2, '0');
  const stamp = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
  return `${stamp}-${crypto.randomBytes(2).toString('hex')}`;
}

export function jobPaths(stateDir, jobId) {
  const dir = path.join(stateDir, 'jobs');
  return {
    dir,
    job: path.join(dir, `${jobId}.json`),
    result: path.join(dir, `${jobId}.result.json`),
    cancel: path.join(dir, `${jobId}.cancel`),
  };
}

/** Map plugin config to the job `engine` block. */
export function jobEngine(config) {
  return {
    config: config.engine?.config ?? '',
    stop_script: config.engine?.stopScript ?? '',
    start_script: config.engine?.startScript ?? '',
    start_timeout_s: config.engine?.startTimeoutS ?? 600,
    memory_layers: config.engine?.memoryLayers ?? '20-35',
    memory_rank: config.engine?.memoryRank ?? 64,
    base_model: config.model ?? '',
  };
}

export function jobSettings(config) {
  const train = config.train && typeof config.train === 'object' ? config.train : {};
  const bootstrapReplayRatio = Number(config.bootstrapPriorReplayRatio ?? 0.08);
  return {
    trainer: train.trainer ?? DEFAULT_JOB_SETTINGS.trainer,
    generic_ratio: Number(config.genericRatio ?? DEFAULT_JOB_SETTINGS.generic_ratio),
    epochs: train.epochs ?? DEFAULT_JOB_SETTINGS.epochs,
    learning_rate: train.learningRate ?? DEFAULT_JOB_SETTINGS.learning_rate,
    max_generic_prompts: train.maxGenericPrompts ?? DEFAULT_JOB_SETTINGS.max_generic_prompts,
    max_queries_per_memory: train.maxQueriesPerMemory ?? DEFAULT_JOB_SETTINGS.max_queries_per_memory,
    resume: Boolean(train.resume),
    bootstrap_replay_ratio: Number.isFinite(bootstrapReplayRatio) ? bootstrapReplayRatio : 0.08,
  };
}

/**
 * Sleep replay (V2_UPGRADE_SPEC §4.3.3): every pinned memory plus the top K
 * by strength from the already-consolidated pool.  Deduplicated by id.
 * @param {object[]} memories trainable, already consolidated memories
 * @param {number} [k]
 */
export function selectReplayMemories(memories, k = DEFAULT_REPLAY_K) {
  const limit = Number.isInteger(k) && k >= 0 ? k : DEFAULT_REPLAY_K;
  const sorted = [...(Array.isArray(memories) ? memories : [])]
    .sort((a, b) => (Number(b.strength) - Number(a.strength))
      || (Number(b.mentions) - Number(a.mentions))
      || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const picked = new Map();
  for (const memory of sorted) {
    if (memory.pinned) picked.set(memory.id, memory);
  }
  for (const memory of sorted.slice(0, limit)) picked.set(memory.id, memory);
  return [...picked.values()];
}

/**
 * Build a job object per CONTRACT.md §3.1.
 * @param {object} config effective config
 * @param {import('./ledger.js').Ledger} ledger
 * @param {{jobId?: string, mode?: 'digest'|'train'|'full', now?: number, version?: string}} [options]
 */
export function buildJob(config, ledger, { jobId = newJobId(), mode = 'full', now = Date.now(), version = null } = {}) {
  if (!JOB_MODES.includes(mode)) throw new Error(`invalid job mode: ${mode}`);
  const paths = jobPaths(config.stateDir, jobId);
  const stateDir = config.stateDir;
  const job = {
    job_id: jobId,
    mode,
    state_dir: stateDir,
    result: paths.result,
    cancel_file: paths.cancel,
    api_base: config.apiBase,
    api_key: config.apiKey || '',
    model: config.model,
    engine: jobEngine(config),
    settings: jobSettings(config),
  };

  if (mode === 'digest' || mode === 'full') {
    const turns = ledger.uncapturedTurns(1000).map((turn) => ({ role: turn.role, content: turn.content }));
    const existing = ledger.listMemories()
      .filter((memory) => memory.storedStatus !== 'archived')
      .map((memory) => ({
      id: memory.id,
      summary: memory.summary,
      detail: memory.detail,
      category: memory.category,
      status: memory.status,
      history: memory.history,
      importance: memory.importance,
      mentions: memory.mentions,
      strength: memory.strength,
      entities: memory.entities,
      consolidated: memory.consolidated,
      source_ids: memory.sourceIds,
    }));
    job.digest = { turns, existing_memories: existing };
  }

  if (mode === 'train' || mode === 'full') {
    const trainable = ledger.trainableMemories();
    // Fresh/updated memories not yet in the current weights plus replayed
    // core memories (pinned + top-K strength) already consolidated.
    const fresh = trainable.filter((memory) => !memory.consolidated);
    const replay = selectReplayMemories(
      trainable.filter((memory) => memory.consolidated),
      config.replayK ?? DEFAULT_REPLAY_K,
    );
    const seen = new Set();
    const memories = [];
    for (const [list, isReplay] of [[fresh, false], [replay, true]]) {
      for (const memory of list) {
        if (seen.has(memory.id)) continue;
        seen.add(memory.id);
        memories.push({
          id: memory.id,
          summary: memory.summary,
          detail: memory.detail,
          category: memory.category,
          queries: memory.queries,
          pinned: memory.pinned,
          sample_weight: memory.pinned ? 1.5 : 1.0,
          replay: isReplay,
          importance: memory.importance,
          strength: memory.strength,
          mentions: memory.mentions,
          entities: memory.entities,
          consolidated: memory.consolidated,
        });
      }
    }
    const targetVersion = version || ledger.nextVersion();
    const bootstrapPriorPath = path.join(config.repoDir || '', 'trainer', 'data', 'bootstrap_prior.jsonl');
    job.train = {
      trainer: job.settings.trainer,
      ...(config.modelPath ? { model_path: config.modelPath } : {}),
      memories,
      replay_k: config.replayK ?? DEFAULT_REPLAY_K,
      generic_prompts: Array.isArray(config.genericPrompts) ? config.genericPrompts : [],
      bootstrap_prior_path: bootstrapPriorPath,
      bootstrap_replay_ratio: job.settings.bootstrap_replay_ratio,
      output: path.join(stateDir, 'memory.safetensors'),
      checkpoint: path.join(stateDir, 'checkpoint.safetensors'),
      version: targetVersion,
    };
  }

  if (mode === 'bootstrap') {
    const bootstrapPriorPath = path.join(config.repoDir || '', 'trainer', 'data', 'bootstrap_prior.jsonl');
    job.bootstrap = {
      trainer: job.settings.trainer,
      ...(config.modelPath ? { model_path: config.modelPath } : {}),
      prior_path: bootstrapPriorPath,
      generic_prompts: Array.isArray(config.genericPrompts) ? config.genericPrompts : [],
      output: path.join(stateDir, 'memory_v0_bootstrap.safetensors'),
      memory_output: path.join(stateDir, 'memory.safetensors'),
      version: 'v0',
    };
  }

  return job;
}

/** Parse one stdout line from the trainer; returns null for non-JSON noise. */
export function parseTrainerLine(line) {
  const text = String(line ?? '').trim();
  if (!text.startsWith('{')) return null;
  try {
    const value = JSON.parse(text);
    if (!value || typeof value !== 'object') return null;
    return value;
  } catch {
    return null;
  }
}

/** Parse a trainer result file (tolerates ```json fences and surrounding text). */
export function parseTrainerResult(text) {
  if (typeof text !== 'string') return null;
  let cleaned = text.trim();
  const fence = /```(?:json)?\s*([\s\S]*?)```/i.exec(cleaned);
  if (fence) cleaned = fence[1].trim();
  const start = cleaned.indexOf('{');
  const end = cleaned.lastIndexOf('}');
  if (start === -1 || end === -1 || end <= start) return null;
  try {
    const value = JSON.parse(cleaned.slice(start, end + 1));
    return value && typeof value === 'object' ? value : null;
  } catch {
    return null;
  }
}

export function readJobResult(resultPath) {
  try {
    return parseTrainerResult(fs.readFileSync(resultPath, 'utf8'));
  } catch (error) {
    if (error && (error.code === 'ENOENT' || error.code === 'ENOTDIR')) return null;
    throw error;
  }
}

function tail(text, max = 2000) {
  const value = String(text ?? '');
  return value.length > max ? value.slice(-max) : value;
}

/**
 * Runs trainer jobs one at a time.
 */
export class TrainerRunner {
  /**
   * @param {object} deps
   * @param {() => object} deps.getConfig
   * @param {import('./ledger.js').Ledger} deps.ledger
   * @param {() => number} [deps.now]
   * @param {Function} [deps.spawnImpl]
   * @param {object} [deps.logger]
   * @param {number} [deps.cancelGraceMs] how long to wait after SIGTERM before SIGKILL
   */
  constructor(deps) {
    this.getConfig = deps.getConfig;
    this.ledger = deps.ledger;
    this.now = deps.now || (() => Date.now());
    this.spawnImpl = deps.spawnImpl || nodeSpawn;
    this.logger = deps.logger || null;
    this.cancelGraceMs = deps.cancelGraceMs ?? 20000;
    this.state = { active: false, id: null, mode: null, phase: null, progress: 0, message: '', startedAt: null, error: null, cancelled: false };
    this.current = null;
  }

  isActive() {
    return this.state.active;
  }

  getState() {
    return { ...this.state };
  }

  /**
   * Start a job and resolve when it finishes.
   * @param {'digest'|'train'|'full'} mode
   * @returns {Promise<{jobId:string, mode:string, ok:boolean, cancelled:boolean, result:object|null, error:string|null, elapsedMs:number}>}
   */
  run(mode) {
    if (this.state.active) throw new ApiError(409, 'a job is already running');
    const config = this.getConfig();
    const jobId = newJobId(this.now());
    const paths = jobPaths(config.stateDir, jobId);
    const job = buildJob(config, this.ledger, { jobId, mode, now: this.now() });
    fs.mkdirSync(paths.dir, { recursive: true });
    fs.writeFileSync(paths.job, JSON.stringify(job, null, 2));
    try { fs.rmSync(paths.cancel, { force: true }); } catch { /* ignore */ }
    try { fs.rmSync(paths.result, { force: true }); } catch { /* ignore */ }

    this.state = {
      active: true, id: jobId, mode, phase: mode === 'train' ? 'train' : 'digest',
      progress: 0, message: '', startedAt: new Date(this.now()).toISOString(), error: null, cancelled: false,
    };

    const trainerCwd = path.join(config.repoDir, 'trainer');
    const env = {
      ...process.env,
      PYTHONPATH: [trainerCwd, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
      PYTHONUNBUFFERED: '1',
    };

    return new Promise((resolve) => {
      let settled = false;
      let stderrTail = '';
      let stdoutTail = '';
      let lineBuffer = '';
      let child;
      let killTimer = null;

      const finish = (outcome) => {
        if (settled) return;
        settled = true;
        if (killTimer) clearTimeout(killTimer);
        this.current = null;
        this.state = {
          ...this.state,
          active: false,
          phase: outcome.cancelled ? 'cancelled' : (outcome.ok ? 'done' : 'error'),
          error: outcome.error,
          cancelled: outcome.cancelled,
          progress: outcome.ok ? 1 : this.state.progress,
        };
        if (outcome.error) this.state.message = outcome.error;
        try { fs.rmSync(paths.cancel, { force: true }); } catch { /* ignore */ }
        resolve(outcome);
      };

      const handleLine = (line) => {
        const message = parseTrainerLine(line);
        if (!message) {
          if (line.trim()) stdoutTail = tail(`${stdoutTail}\n${line}`, 2000);
          return;
        }
        if (message.type === 'progress') {
          if (typeof message.phase === 'string') this.state.phase = message.phase;
          if (typeof message.progress === 'number' && Number.isFinite(message.progress)) {
            this.state.progress = Math.max(0, Math.min(1, message.progress));
          }
          if (typeof message.message === 'string') this.state.message = message.message;
        } else if (message.type === 'result') {
          this.state.message = message.ok ? 'done' : (message.error || 'failed');
        }
      };

      try {
        child = this.spawnImpl(config.trainerPython, ['-m', 'moemem_trainer.pipeline', '--job', paths.job], {
          cwd: trainerCwd,
          env,
          stdio: ['ignore', 'pipe', 'pipe'],
        });
      } catch (error) {
        finish({
          jobId, mode, ok: false, cancelled: false, result: null,
          error: `failed to spawn trainer: ${error.message}`, elapsedMs: 0,
        });
        return;
      }
      this.current = { child, jobId, mode, cancelRequested: false };

      if (child.stdout) {
        child.stdout.setEncoding('utf8');
        child.stdout.on('data', (chunk) => {
          lineBuffer += chunk;
          let index;
          while ((index = lineBuffer.indexOf('\n')) !== -1) {
            const line = lineBuffer.slice(0, index);
            lineBuffer = lineBuffer.slice(index + 1);
            handleLine(line);
          }
        });
      }
      if (child.stderr) {
        child.stderr.setEncoding('utf8');
        child.stderr.on('data', (chunk) => {
          stderrTail = tail(stderrTail + chunk, 2000);
        });
      }

      const startedAt = Date.now();
      child.on('error', (error) => {
        finish({
          jobId, mode, ok: false, cancelled: false, result: null,
          error: `trainer process error: ${error.message}`, elapsedMs: Date.now() - startedAt,
        });
      });
      child.on('close', (code, signal) => {
        if (lineBuffer.trim()) handleLine(lineBuffer);
        let result = null;
        try { result = readJobResult(paths.result); } catch { result = null; }
        const cancelled = Boolean(result?.cancelled) || this.current?.cancelRequested === true || code === 130;
        let ok = false;
        let error = null;
        if (cancelled) {
          ok = false;
          error = result?.error || 'cancelled';
        } else if (code === 0 && result && result.ok === true) {
          ok = true;
        } else if (code === 0 && (!result || result.ok === undefined)) {
          ok = false;
          error = 'trainer exited 0 without a valid result file';
        } else {
          ok = false;
          error = (result && typeof result.error === 'string' && result.error)
            || stderrTail.trim()
            || stdoutTail.trim()
            || `trainer exited with code ${code}${signal ? ` (signal ${signal})` : ''}`;
        }
        finish({
          jobId, mode, ok, cancelled, result,
          error: ok ? null : error, elapsedMs: Date.now() - startedAt,
        });
      });

      // Guard against a stale cancel request arriving between spawn and registration.
      if (fs.existsSync(paths.cancel)) this.cancel();
    });
  }

  /** Request cancellation: write the cancel file, SIGTERM, then SIGKILL after grace. */
  cancel() {
    if (!this.current) return false;
    const config = this.getConfig();
    const { jobId, child } = this.current;
    if (this.current.cancelRequested) return true;
    this.current.cancelRequested = true;
    this.state.cancelled = true;
    const paths = jobPaths(config.stateDir, jobId);
    try { fs.writeFileSync(paths.cancel, new Date(this.now()).toISOString()); } catch { /* ignore */ }
    try { child.kill('SIGTERM'); } catch { /* ignore */ }
    const timer = setTimeout(() => {
      try {
        if (this.current && this.current.child === child) child.kill('SIGKILL');
      } catch { /* ignore */ }
    }, this.cancelGraceMs);
    if (typeof timer.unref === 'function') timer.unref();
    return true;
  }
}
