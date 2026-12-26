/**
 * Configuration defaults, validation and persistence helpers for the MoEMem
 * plugin. Everything in this module is plain Node (no DSH imports) so it can
 * be unit tested in isolation.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export const CATEGORIES = ['人物与关系', '偏好与习惯', '长期背景与项目', '待消化队列'];
export const WRITE_MODES = ['auto', 'confirm', 'mixed'];
export const RECALL_MODES = ['weight_only', 'hybrid', 'context_fallback'];
export const SCHEDULED_MODES = ['off', '1h', '6h', '12h', 'daily'];
export const SLEEP_POLICIES = ['wake', 'reject', 'queue'];
export const CAPTURE_POLICIES = ['all', 'chat_only', 'opt_in'];
export const DEFAULT_SLEEP_REJECT_MESSAGE = 'MoEMem is sleeping to consolidate memories, please retry later.';

/** Categories that the digest prompt is allowed to produce, with common aliases. */
const CATEGORY_ALIASES = new Map([
  ['人物与关系', '人物与关系'], ['人物关系', '人物与关系'], ['关系', '人物与关系'],
  ['people', '人物与关系'], ['relationships', '人物与关系'], ['people & relationships', '人物与关系'],
  ['偏好与习惯', '偏好与习惯'], ['偏好', '偏好与习惯'], ['习惯', '偏好与习惯'],
  ['preferences', '偏好与习惯'], ['habits', '偏好与习惯'], ['preferences & habits', '偏好与习惯'],
  ['长期背景与项目', '长期背景与项目'], ['长期背景', '长期背景与项目'], ['背景与项目', '长期背景与项目'], ['项目', '长期背景与项目'],
  ['background', '长期背景与项目'], ['projects', '长期背景与项目'], ['background & projects', '长期背景与项目'],
  ['待消化队列', '待消化队列'], ['待消化', '待消化队列'],
  ['inbox', '待消化队列'], ['pending', '待消化队列'],
]);

export const DEFAULT_SENSITIVE_KEYWORDS = [
  '密码', 'password', 'secret', 'api key', 'apikey', 'api_key',
  '身份证', '银行卡', '信用卡', '私钥', '助记词', '验证码', 'private key',
];

const HOUR = 60 * 60 * 1000;

/** Default configuration (CONTRACT.md §4.1 plus plugin extensions). */
export function defaultConfig() {
  const home = os.homedir();
  return {
    enabled: true,
    stateDir: path.join(home, '.local', 'share', 'moemem'),
    repoDir: path.join(home, 'moemem'),
    modelPath: process.env.MOEMEM_MODEL_PATH || '',
    trainerPython: 'python3',
    apiBase: 'http://127.0.0.1:8081',
    apiKey: process.env.STRATA_API_KEY || '',
    model: 'qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs',
    engine: {
      config: '/data3/dflash2/config-8081.json',
      stopScript: '/data3/dflash2/stop-dflash2.sh',
      startScript: '/data3/dflash2/switch-to-dflash2.sh',
      startTimeoutS: 600,
      memoryLayers: '20-35',
      memoryRank: 64,
    },
    frequency: {
      idleMinutes: 15,
      scheduled: 'off',
      scheduledTime: '03:00',
    },
    writeMode: 'auto',
    recallMode: 'context_fallback',
    genericRatio: 0.2,
    replayK: 10,
    captureEnabled: true,
    autoReload: true,
    // --- v4 gateway policies (V4_GATEWAY_REFACTOR_SPEC §2.3, §4.1, §4.5) ---
    sleepPolicy: 'reject',
    sleepRejectMessage: DEFAULT_SLEEP_REJECT_MESSAGE,
    sleepQueueTimeoutMs: 120000,
    capturePolicy: 'all',
    refineAgentTurns: true,
    bootstrapPriorReplayRatio: 0.08,
    bootstrapAssetPath: '',
    // --- extensions (not in §4.1, safe defaults) ---
    backup: { dir: '', keep: 10, daily: true, namePattern: '{expert}_{version}_{date}_{time}.safetensors' },
    sensitiveKeywords: [...DEFAULT_SENSITIVE_KEYWORDS],
    genericPrompts: [],
    maxTurnChars: 4000,
    maxTurnsPerDigest: 500,
    maxStoredTurns: 5000,
    train: {
      epochs: 80,
      learningRate: 0.001,
      maxGenericPrompts: 24,
      maxQueriesPerMemory: 3,
      resume: false,
    },
  };
}

/** Expand a leading `~` (or `~/`) against the current user's home directory. */
export function expandHome(value, home = os.homedir()) {
  if (typeof value !== 'string' || value.length === 0) return value;
  if (value === '~') return home;
  if (value.startsWith('~/') || value.startsWith('~\\')) return path.join(home, value.slice(2));
  return value;
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/** Recursively merge `patch` over `base`; arrays and scalars are replaced. */
export function mergeConfig(base, patch) {
  if (!isPlainObject(patch)) return structuredClone(base);
  const out = structuredClone(base);
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined) continue;
    if (isPlainObject(value) && isPlainObject(out[key])) out[key] = mergeConfig(out[key], value);
    else out[key] = structuredClone(value);
  }
  return out;
}

const isString = (v) => typeof v === 'string';
const isBool = (v) => typeof v === 'boolean';
const isFiniteNumber = (v) => typeof v === 'number' && Number.isFinite(v);
const isInt = (v) => Number.isInteger(v);

function checkRange(errors, name, value, min, max, { int = false } = {}) {
  if (int ? !isInt(value) : !isFiniteNumber(value)) {
    errors.push(`${name} must be ${int ? 'an integer' : 'a number'}`);
    return;
  }
  if (value < min || value > max) errors.push(`${name} must be between ${min} and ${max}`);
}

/**
 * Validate a full configuration object.
 * @returns {{ok: boolean, errors: string[], config: object}}
 */
export function validateConfig(input) {
  const errors = [];
  const defaults = defaultConfig();
  const config = mergeConfig(defaults, isPlainObject(input) ? input : {});

  if (!isBool(config.enabled)) errors.push('enabled must be a boolean');
  if (!isString(config.stateDir) || config.stateDir.trim() === '') errors.push('stateDir must be a non-empty string');
  if (!isString(config.repoDir) || config.repoDir.trim() === '') errors.push('repoDir must be a non-empty string');
  if (!isString(config.trainerPython) || config.trainerPython.trim() === '') errors.push('trainerPython must be a non-empty string');
  if (!isString(config.apiBase) || !/^https?:\/\//i.test(config.apiBase)) errors.push('apiBase must be an http(s) URL');
  if (!isString(config.apiKey)) errors.push('apiKey must be a string');
  if (!isString(config.model) || config.model.trim() === '') errors.push('model must be a non-empty string');
  if (!isBool(config.captureEnabled)) errors.push('captureEnabled must be a boolean');
  if (!isBool(config.autoReload)) errors.push('autoReload must be a boolean');
  if (!WRITE_MODES.includes(config.writeMode)) errors.push(`writeMode must be one of ${WRITE_MODES.join(', ')}`);
  if (!RECALL_MODES.includes(config.recallMode)) errors.push(`recallMode must be one of ${RECALL_MODES.join(', ')}`);
  if (!SLEEP_POLICIES.includes(config.sleepPolicy)) errors.push(`sleepPolicy must be one of ${SLEEP_POLICIES.join(', ')}`);
  if (!isString(config.sleepRejectMessage) || !config.sleepRejectMessage.trim()) errors.push('sleepRejectMessage must be a non-empty string');
  checkRange(errors, 'sleepQueueTimeoutMs', config.sleepQueueTimeoutMs, 1000, 600000, { int: true });
  if (!CAPTURE_POLICIES.includes(config.capturePolicy)) errors.push(`capturePolicy must be one of ${CAPTURE_POLICIES.join(', ')}`);
  if (!isBool(config.refineAgentTurns)) errors.push('refineAgentTurns must be a boolean');
  checkRange(errors, 'bootstrapPriorReplayRatio', config.bootstrapPriorReplayRatio, 0, 0.5);
  if (!isString(config.bootstrapAssetPath)) errors.push('bootstrapAssetPath must be a string');
  if (!isString(config.modelPath)) errors.push('modelPath must be a string');
  checkRange(errors, 'genericRatio', config.genericRatio, 0, 1);
  checkRange(errors, 'replayK', config.replayK, 0, 100, { int: true });
  checkRange(errors, 'maxTurnChars', config.maxTurnChars, 100, 100000, { int: true });
  checkRange(errors, 'maxTurnsPerDigest', config.maxTurnsPerDigest, 1, 100000, { int: true });
  checkRange(errors, 'maxStoredTurns', config.maxStoredTurns, 10, 1000000, { int: true });

  const engine = config.engine;
  if (!isPlainObject(engine)) {
    errors.push('engine must be an object');
  } else {
    for (const key of ['config', 'stopScript', 'startScript']) {
      if (!isString(engine[key]) || engine[key].trim() === '') errors.push(`engine.${key} must be a non-empty string`);
    }
    if (!isString(engine.memoryLayers) || !/^\d+-\d+$/.test(engine.memoryLayers)) {
      errors.push('engine.memoryLayers must look like "20-35"');
    }
    checkRange(errors, 'engine.memoryRank', engine.memoryRank, 1, 4096, { int: true });
    checkRange(errors, 'engine.startTimeoutS', engine.startTimeoutS, 1, 3600);
  }

  const frequency = config.frequency;
  if (!isPlainObject(frequency)) {
    errors.push('frequency must be an object');
  } else {
    checkRange(errors, 'frequency.idleMinutes', frequency.idleMinutes, 1, 1440, { int: true });
    if (!SCHEDULED_MODES.includes(frequency.scheduled)) {
      errors.push(`frequency.scheduled must be one of ${SCHEDULED_MODES.join(', ')}`);
    }
    if (!isString(frequency.scheduledTime) || !/^([01]\d|2[0-3]):[0-5]\d$/.test(frequency.scheduledTime)) {
      errors.push('frequency.scheduledTime must be HH:MM (24h)');
    }
  }

  const backup = config.backup;
  if (!isPlainObject(backup)) {
    errors.push('backup must be an object');
  } else {
    if (!isString(backup.dir)) errors.push('backup.dir must be a string');
    checkRange(errors, 'backup.keep', backup.keep, 1, 100, { int: true });
    if (!isBool(backup.daily)) errors.push('backup.daily must be a boolean');
    if (!isString(backup.namePattern) || !backup.namePattern.trim() || backup.namePattern.length > 200) errors.push('backup.namePattern must be a non-empty string up to 200 characters');
  }

  if (!Array.isArray(config.sensitiveKeywords) || config.sensitiveKeywords.some((k) => !isString(k))) {
    errors.push('sensitiveKeywords must be an array of strings');
  }
  if (!Array.isArray(config.genericPrompts) || config.genericPrompts.some((k) => !isString(k))) {
    errors.push('genericPrompts must be an array of strings');
  }
  const train = config.train;
  if (!isPlainObject(train)) {
    errors.push('train must be an object');
  } else {
    checkRange(errors, 'train.epochs', train.epochs, 1, 10000, { int: true });
    checkRange(errors, 'train.learningRate', train.learningRate, 0, 1);
    checkRange(errors, 'train.maxGenericPrompts', train.maxGenericPrompts, 0, 1000, { int: true });
    checkRange(errors, 'train.maxQueriesPerMemory', train.maxQueriesPerMemory, 1, 50, { int: true });
    if (!isBool(train.resume)) errors.push('train.resume must be a boolean');
  }

  return { ok: errors.length === 0, errors, config };
}

/** Map arbitrary category strings (including English aliases) to a contract category. */
export function normalizeCategory(value) {
  if (typeof value !== 'string') return '待消化队列';
  const trimmed = value.trim();
  if (CATEGORIES.includes(trimmed)) return trimmed;
  return CATEGORY_ALIASES.get(trimmed.toLowerCase()) || '待消化队列';
}

/** Read `<stateDir>/config.json`; returns {} when missing or unreadable. */
export function readConfigFile(file) {
  try {
    const text = fs.readFileSync(file, 'utf8');
    const parsed = JSON.parse(text);
    return isPlainObject(parsed) ? parsed : {};
  } catch (error) {
    if (error && error.code === 'ENOENT') return {};
    throw new Error(`cannot read config file ${file}: ${error.message}`);
  }
}

/** Atomically write the config file (tmp + rename). */
export function writeConfigFile(file, config) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(config, null, 2)}\n`, 'utf8');
  fs.renameSync(tmp, file);
  try { fs.chmodSync(file, 0o600); } catch { /* best effort */ }
  return file;
}

/** Resolve the effective config: defaults <- plugin row config <- config file. */
export function resolveConfig({ pluginConfig = {}, configFile } = {}) {
  const base = validateConfig(pluginConfig);
  const fileConfig = configFile ? readConfigFile(configFile) : {};
  const merged = validateConfig(mergeConfig(base.config, fileConfig));
  return {
    config: merged.config,
    errors: [...base.errors, ...merged.errors],
    ok: base.ok && merged.ok,
  };
}

export const HOUR_MS = HOUR;
