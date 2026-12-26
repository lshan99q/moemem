/**
 * Backup policy (CONTRACT.md §4.4): default `<stateDir>/backups/`, keep the
 * newest 10 backups, one per day when enabled. Backups contain a consistent
 * SQLite copy plus memory.safetensors and config.json when present.
 */
import fs from 'node:fs';
import path from 'node:path';
import { ApiError } from './errors.js';

export const DEFAULT_BACKUP_KEEP = 10;
export const DEFAULT_BACKUP_NAME_PATTERN = '{expert}_{version}_{date}_{time}.safetensors';

/** Strip path separators, control chars and traversal sequences from one name fragment. */
export function sanitizeNameSegment(value) {
  return String(value ?? '')
    .normalize('NFC')
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '_')
    .replace(/\.{2,}/g, '_')
    .replace(/\s+/g, '_')
    .slice(0, 80);
}

/** Render backup.namePattern (placeholders: expert expertId version rank date time timestamp). */
export function renderBackupName(pattern, vars = {}, now = Date.now()) {
  const d = new Date(now);
  const p2 = (n) => String(n).padStart(2, '0');
  const table = {
    expert: vars.expert || 'expert',
    expertId: vars.expertId || 'default',
    version: vars.version || 'v0',
    rank: vars.rank ?? '',
    date: `${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}`,
    time: `${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}`,
    timestamp: Math.floor(d.getTime() / 1000),
  };
  const source = typeof pattern === 'string' && pattern.trim() ? pattern.trim() : DEFAULT_BACKUP_NAME_PATTERN;
  let out = source.replace(/\{(\w+)\}/g, (m, key) => (key in table ? sanitizeNameSegment(table[key]) : ''));
  out = out.replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '_').replace(/\.{2,}/g, '_').replace(/^[.\s]+/, '').slice(0, 200);
  if (!/\.safetensors$/i.test(out)) out += '.safetensors';
  if (/^\.safetensors$/i.test(out)) out = 'backup.safetensors';
  return out;
}

/** Return dir/name, appending -2, -3 ... when the file already exists. */
export function uniqueFilePath(dir, name) {
  let target = path.join(dir, name);
  if (!fs.existsSync(target)) return target;
  const ext = '.safetensors';
  const base = name.slice(0, -ext.length);
  for (let i = 2; i < 10000; i += 1) {
    target = path.join(dir, `${base}-${i}${ext}`);
    if (!fs.existsSync(target)) return target;
  }
  return path.join(dir, `${base}-${Date.now()}${ext}`);
}

export function defaultBackupSettings(config) {
  return {
    dir: path.join(config.stateDir, 'backups'),
    keep: DEFAULT_BACKUP_KEEP,
    daily: true,
    namePattern: DEFAULT_BACKUP_NAME_PATTERN,
  };
}

export function normalizeBackupSettings(input, config) {
  const base = defaultBackupSettings(config);
  const raw = input && typeof input === 'object' ? input : {};
  const dir = typeof raw.dir === 'string' && raw.dir.trim() ? raw.dir.trim() : base.dir;
  const keepRaw = Number(raw.keep);
  const keep = Number.isFinite(keepRaw) ? Math.max(1, Math.min(1000, Math.floor(keepRaw))) : base.keep;
  const daily = raw.daily === undefined ? base.daily : Boolean(raw.daily);
  const namePattern = typeof raw.namePattern === 'string' && raw.namePattern.trim()
    ? raw.namePattern.trim().slice(0, 200) : base.namePattern;
  return { dir, keep, daily, namePattern };
}

export function validateBackupSettings(input, config) {
  const errors = [];
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return { ok: false, errors: ['backup settings must be an object'], settings: defaultBackupSettings(config) };
  }
  if (input.dir !== undefined && (typeof input.dir !== 'string' || !input.dir.trim())) errors.push('dir must be a non-empty string');
  if (input.keep !== undefined) {
    const keep = Number(input.keep);
    if (!Number.isInteger(keep) || keep < 1 || keep > 1000) errors.push('keep must be an integer between 1 and 1000');
  }
  if (input.daily !== undefined && typeof input.daily !== 'boolean') errors.push('daily must be a boolean');
  if (input.namePattern !== undefined && (typeof input.namePattern !== 'string' || !input.namePattern.trim() || input.namePattern.length > 200)) {
    errors.push('namePattern must be a non-empty string up to 200 characters');
  }
  return { ok: errors.length === 0, errors, settings: normalizeBackupSettings(input, config) };
}

function pad(number) {
  return String(number).padStart(2, '0');
}

export function backupStamp(now = Date.now()) {
  const date = new Date(now);
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
}

function stampDate(stamp) {
  return `${stamp.slice(0, 4)}-${stamp.slice(4, 6)}-${stamp.slice(6, 8)}`;
}

/** List backup database files, newest first. */
export function listBackups(dir) {
  let names;
  try {
    names = fs.readdirSync(dir);
  } catch (error) {
    if (error && error.code === 'ENOENT') return [];
    throw error;
  }
  return names
    .filter((name) => /^moemem-\d{8}-\d{6}\.db$/.test(name))
    .sort()
    .reverse()
    .map((name) => {
      const stamp = name.slice('moemem-'.length, -'.db'.length);
      return { name, stamp, date: stampDate(stamp), path: path.join(dir, name) };
    });
}

function copyIfExists(source, target) {
  try {
    fs.copyFileSync(source, target);
    return true;
  } catch (error) {
    if (error && error.code === 'ENOENT') return false;
    throw error;
  }
}

/**
 * Create one backup. Returns {stamp, dir, files, kept, removed}.
 */
export function createBackup({ stateDir, db, settings, now = Date.now(), naming = {} }) {
  const resolved = normalizeBackupSettings(settings, { stateDir });
  fs.mkdirSync(resolved.dir, { recursive: true });
  const stamp = backupStamp(now);
  const files = [];
  const dbTarget = path.join(resolved.dir, `moemem-${stamp}.db`);
  const escaped = dbTarget.replace(/'/g, "''");
  let dbBackedUp = false;
  try {
    db.exec(`VACUUM INTO '${escaped}'`);
    dbBackedUp = true;
  } catch {
    // Fallback: checkpoint WAL then copy the main database file.
    try {
      db.exec('PRAGMA wal_checkpoint(TRUNCATE);');
      fs.copyFileSync(path.join(stateDir, 'moemem.db'), dbTarget);
      dbBackedUp = true;
    } catch {
      dbBackedUp = false;
    }
  }
  if (dbBackedUp) files.push(dbTarget);

  const memoryTarget = uniqueFilePath(resolved.dir, renderBackupName(resolved.namePattern, naming, now));
  if (copyIfExists(path.join(stateDir, 'memory.safetensors'), memoryTarget)) {
    files.push(memoryTarget);
    fs.writeFileSync(path.join(resolved.dir, `moemem-${stamp}.meta.json`), JSON.stringify({ weights: path.basename(memoryTarget) }));
  }

  const configTarget = path.join(resolved.dir, `moemem-${stamp}.config.json`);
  if (copyIfExists(path.join(stateDir, 'config.json'), configTarget)) files.push(configTarget);

  const backups = listBackups(resolved.dir);
  const removed = [];
  for (const old of backups.slice(resolved.keep)) {
    try {
      const meta = JSON.parse(fs.readFileSync(path.join(resolved.dir, `moemem-${old.stamp}.meta.json`), 'utf8'));
      if (meta && typeof meta.weights === 'string' && meta.weights === path.basename(meta.weights)) {
        fs.unlinkSync(path.join(resolved.dir, meta.weights));
        removed.push(path.join(resolved.dir, meta.weights));
      }
    } catch { /* no sidecar */ }
    for (const suffix of ['.db', '.safetensors', '.config.json', '.meta.json']) {
      const target = path.join(resolved.dir, `moemem-${old.stamp}${suffix}`);
      try {
        fs.unlinkSync(target);
        removed.push(target);
      } catch (error) {
        if (!error || error.code !== 'ENOENT') throw error;
      }
    }
  }
  return { stamp, dir: resolved.dir, files, kept: Math.min(backups.length, resolved.keep), removed, createdAt: new Date(now).toISOString() };
}

export function todayString(now = Date.now()) {
  const date = new Date(now);
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

/**
 * Run a backup at most once per local day when `settings.daily` is true.
 * Returns null when skipped.
 */
export function maybeDailyBackup({ stateDir, db, settings, ledger, now = Date.now(), naming = {} }) {
  const resolved = normalizeBackupSettings(settings, { stateDir });
  if (!resolved.daily) return null;
  const today = todayString(now);
  const last = ledger ? ledger.getSetting('backupLastAt', null) : null;
  if (last === today) return null;
  const result = createBackup({ stateDir, db, settings: resolved, now, naming });
  if (ledger) ledger.setSetting('backupLastAt', today);
  return result;
}

/** Read and validate a backup database path from the backup settings dir. */
export function resolveBackupFile(dir, name) {
  if (typeof name !== 'string' || !/^moemem-\d{8}-\d{6}\.db$/.test(name)) throw new ApiError(400, 'invalid backup name');
  const target = path.join(dir, name);
  if (!fs.existsSync(target)) throw new ApiError(404, 'backup not found');
  return target;
}
