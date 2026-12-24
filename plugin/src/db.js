/**
 * SQLite ledger bootstrap for MoEMem (CONTRACT.md §4.2, V2_UPGRADE_SPEC §4.1).
 * Uses the built-in `node:sqlite` DatabaseSync (Node >= 24).
 *
 * Schema v2 adds the hippocampus/consolidation columns to `memories`.  Opening
 * an existing v1 database migrates it in place with `ALTER TABLE ... ADD COLUMN`
 * (checked against `PRAGMA table_info`) so every existing row is preserved with
 * the documented defaults.
 */
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

export const SCHEMA_VERSION = 2;

/**
 * Columns added in schema v2.  Each entry is [column, SQL definition]; the
 * order is stable so migrations are deterministic.
 */
export const MEMORY_V2_COLUMNS = [
  ['importance', 'INTEGER NOT NULL DEFAULT 3'],
  ['mentions', 'INTEGER NOT NULL DEFAULT 1'],
  ['strength', 'REAL NOT NULL DEFAULT 1.0'],
  ['entities_json', "TEXT NOT NULL DEFAULT '[]'"],
  ['consolidated', 'INTEGER NOT NULL DEFAULT 0'],
  // Not part of the original §4.1 table but needed to "保留来源" for
  // consolidate; added through the same idempotent migration path.
  ['source_ids_json', "TEXT NOT NULL DEFAULT '[]'"],
];

export const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY, summary TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '',
  category TEXT NOT NULL DEFAULT '待消化队列', status TEXT NOT NULL DEFAULT 'pending',
  pinned INTEGER NOT NULL DEFAULT 0, sensitive INTEGER NOT NULL DEFAULT 0,
  confirmations INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  last_used_at TEXT, queries_json TEXT NOT NULL DEFAULT '[]', history_json TEXT NOT NULL DEFAULT '[]',
  version TEXT,
  importance INTEGER NOT NULL DEFAULT 3, mentions INTEGER NOT NULL DEFAULT 1,
  strength REAL NOT NULL DEFAULT 1.0, entities_json TEXT NOT NULL DEFAULT '[]',
  consolidated INTEGER NOT NULL DEFAULT 0, source_ids_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS pending_turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT,
  created_at TEXT, captured INTEGER NOT NULL DEFAULT 0, job_id TEXT
);
CREATE TABLE IF NOT EXISTS snapshots (
  version TEXT PRIMARY KEY, path TEXT NOT NULL, bytes INTEGER, created_at TEXT,
  reason TEXT, metrics_json TEXT, ledger_json TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, type TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_pending_turns_captured ON pending_turns (captured, id);
CREATE INDEX IF NOT EXISTS idx_events_at ON events (id DESC);
`;

/**
 * Idempotently add the v2 columns to an existing `memories` table.
 * @returns {string[]} the columns that were actually added
 */
export function migrateMemoryColumns(db) {
  const existing = new Set(
    db.prepare('PRAGMA table_info(memories)').all().map((row) => String(row.name)),
  );
  const added = [];
  for (const [column, definition] of MEMORY_V2_COLUMNS) {
    if (existing.has(column)) continue;
    db.exec(`ALTER TABLE memories ADD COLUMN ${column} ${definition};`);
    added.push(column);
  }
  // Pinned core memories are immune to decay and locked at strength >= 3.0.
  if (added.includes('strength')) {
    db.exec('UPDATE memories SET strength = 3.0 WHERE pinned = 1 AND strength < 3.0;');
  }
  return added;
}

/**
 * Open (and migrate) the ledger database.
 * @param {string} dbPath absolute path, or ':memory:' for tests
 */
export function openDatabase(dbPath) {
  if (dbPath !== ':memory:') fs.mkdirSync(path.dirname(dbPath), { recursive: true });
  const db = new DatabaseSync(dbPath);
  try {
    if (dbPath !== ':memory:') db.exec('PRAGMA journal_mode = WAL;');
    db.exec('PRAGMA foreign_keys = ON;');
    db.exec(SCHEMA_SQL);
    migrateMemoryColumns(db);
    db.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`);
  } catch (error) {
    try { db.close(); } catch { /* ignore */ }
    throw error;
  }
  return db;
}

/** Run `fn` inside a transaction, rolling back on error. */
export function transaction(db, fn) {
  db.exec('BEGIN IMMEDIATE');
  try {
    const result = fn();
    db.exec('COMMIT');
    return result;
  } catch (error) {
    try { db.exec('ROLLBACK'); } catch { /* ignore */ }
    throw error;
  }
}

export function closeDatabase(db) {
  if (!db) return;
  try { db.close(); } catch { /* ignore */ }
}
