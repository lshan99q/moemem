/**
 * Ledger data access: memories, pending turns, snapshots, settings and events.
 * Pure Node (no DSH imports) so it can be unit tested against an in-memory DB.
 */
import crypto from 'node:crypto';
import { CATEGORIES, normalizeCategory } from './config.js';
import { transaction } from './db.js';

export const MEMORY_STATUSES = ['pending', 'internalized', 'archived'];
/** Strength/importance bounds from V2_UPGRADE_SPEC §4.1. */
export const MIN_STRENGTH = 0.0;
export const MAX_STRENGTH = 5.0;
export const PINNED_MIN_STRENGTH = 3.0;
export const MIN_IMPORTANCE = 1;
export const MAX_IMPORTANCE = 5;
export const DEFAULT_IMPORTANCE = 3;
export const DEFAULT_STRENGTH = 1.0;
/** Memories entering the neocortex training pool (spec §4.3.2). */
export const ENTRY_STRENGTH = 0.6;
export const ENTRY_IMPORTANCE = 3;
export const ENTRY_MENTIONS = 2;
/** Ebbinghaus decay half-life factor: strength *= exp(-days / 30). */
export const DECAY_DAYS = 30.0;
export const DECAY_FLOOR = 0.05;
export const DECAY_GRACE_DAYS = 1;
export const REINFORCE_STRENGTH_STEP = 0.5;

export function nowIso(now = Date.now()) {
  return new Date(now).toISOString();
}

export function parseJson(text, fallback) {
  if (typeof text !== 'string' || text === '') return fallback;
  try {
    const value = JSON.parse(text);
    return value === null || value === undefined ? fallback : value;
  } catch {
    return fallback;
  }
}

export function versionNumber(version) {
  const match = /^v(\d+)$/.exec(String(version ?? ''));
  return match ? Number(match[1]) : -1;
}

export function formatVersion(number) {
  return `v${number}`;
}

export function generateMemoryId(now = Date.now()) {
  return `m_${now.toString(36)}_${crypto.randomBytes(3).toString('hex')}`;
}

/** Stored status is `pending` or `internalized`; pinned is a separate flag. */
export function normalizeStatus(status, fallback = 'pending') {
  if (status === 'pinned') return { status: 'internalized', pinned: true };
  if (status === 'internalized') return { status: 'internalized', pinned: undefined };
  if (status === 'pending') return { status: 'pending', pinned: undefined };
  if (status === 'archived' || status === 'superseded') return { status: 'archived', pinned: undefined };
  return { status: fallback, pinned: undefined };
}

/** API-facing status: pinned memories report `pinned` (internalized semantics). */
export function displayStatus(row) {
  if (row.status === 'archived') return 'archived';
  return row.pinned ? 'pinned' : row.status;
}

export function clampNumber(value, min, max, fallback) {
  const number = Number(value);
  if (!Number.isFinite(number)) return fallback;
  return Math.max(min, Math.min(max, number));
}

export function normalizeImportance(value, fallback = DEFAULT_IMPORTANCE) {
  const number = Number(value);
  if (!Number.isFinite(number)) return fallback;
  return Math.max(MIN_IMPORTANCE, Math.min(MAX_IMPORTANCE, Math.round(number)));
}

export function normalizeStrength(value, fallback = DEFAULT_STRENGTH) {
  return clampNumber(value, MIN_STRENGTH, MAX_STRENGTH, fallback);
}

export function normalizeMentions(value, fallback = 1) {
  const number = Number(value);
  if (!Number.isFinite(number)) return fallback;
  return Math.max(1, Math.round(number));
}

/** Normalise entity tags: trimmed, unique, capped. */
export function normalizeEntities(entities) {
  if (!Array.isArray(entities)) return [];
  const seen = new Set();
  const out = [];
  for (const entity of entities) {
    if (typeof entity !== 'string') continue;
    const trimmed = entity.trim().slice(0, 120);
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
    if (out.length >= 32) break;
  }
  return out;
}

function normalizeSourceIds(ids) {
  if (!Array.isArray(ids)) return [];
  const seen = new Set();
  const out = [];
  for (const id of ids) {
    if (typeof id !== 'string') continue;
    const trimmed = id.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
    if (out.length >= 64) break;
  }
  return out;
}

export function mapMemory(row) {
  if (!row) return null;
  return {
    id: row.id,
    summary: row.summary,
    detail: row.detail,
    category: row.category,
    status: displayStatus(row),
    storedStatus: row.status,
    pinned: Boolean(row.pinned),
    sensitive: Boolean(row.sensitive),
    confirmations: Number(row.confirmations ?? 0),
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    lastUsedAt: row.last_used_at ?? null,
    queries: parseJson(row.queries_json, []),
    history: parseJson(row.history_json, []),
    version: row.version ?? null,
    importance: normalizeImportance(row.importance),
    mentions: normalizeMentions(row.mentions),
    strength: normalizeStrength(row.strength),
    entities: normalizeEntities(parseJson(row.entities_json, [])),
    consolidated: Boolean(row.consolidated),
    sourceIds: normalizeSourceIds(parseJson(row.source_ids_json, [])),
  };
}

/**
 * Why a memory may enter the training pool, or null when it must stay in the
 * hippocampus ledger (V2_UPGRADE_SPEC §4.3.2).
 */
export function memoryGateReason(memory) {
  if (!memory) return null;
  if (memory.pinned) return 'pinned';
  if (memory.importance >= ENTRY_IMPORTANCE && memory.strength >= ENTRY_STRENGTH) return 'importance';
  if (memory.mentions >= ENTRY_MENTIONS && memory.strength >= ENTRY_STRENGTH) return 'mentions';
  return null;
}

export function isTrainableMemory(memory) {
  if (!memory) return false;
  const stored = memory.storedStatus
    || (memory.status === 'pinned' ? 'internalized' : memory.status);
  if (stored !== 'internalized') return false;
  return memoryGateReason(memory) !== null;
}

function normalizeQueries(queries) {
  if (!Array.isArray(queries)) return [];
  const seen = new Set();
  const out = [];
  for (const query of queries) {
    if (typeof query !== 'string') continue;
    const trimmed = query.trim().slice(0, 500);
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
    if (out.length >= 20) break;
  }
  return out;
}

export class Ledger {
  constructor(db) {
    this.db = db;
  }

  // ------------------------------------------------------------------ memories

  /** @param {{category?: string, status?: string, q?: string}} [filter] */
  listMemories(filter = {}) {
    const clauses = [];
    const params = [];
    if (filter.category) {
      clauses.push('category = ?');
      params.push(normalizeCategory(filter.category));
    }
    if (filter.status) {
      if (filter.status === 'pinned') {
        clauses.push("pinned = 1 AND status != 'archived'");
      } else if (filter.status === 'pending' || filter.status === 'internalized' || filter.status === 'archived') {
        clauses.push('status = ?');
        params.push(filter.status);
      }
    }
    const q = typeof filter.q === 'string' ? filter.q.trim().toLowerCase() : '';
    if (q) {
      clauses.push('(instr(lower(summary), ?) > 0 OR instr(lower(detail), ?) > 0 OR instr(lower(category), ?) > 0 OR instr(lower(entities_json), ?) > 0)');
      params.push(q, q, q, q);
    }
    const where = clauses.length ? `WHERE ${clauses.join(' AND ')}` : '';
    const rows = this.db.prepare(`SELECT * FROM memories ${where} ORDER BY pinned DESC, updated_at DESC, id DESC`).all(...params);
    return rows.map(mapMemory);
  }

  countMemories() {
    const row = this.db.prepare(`
      SELECT COUNT(*) AS total,
             SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending,
             SUM(CASE WHEN status = 'internalized' THEN 1 ELSE 0 END) AS internalized,
             SUM(CASE WHEN pinned = 1 AND status != 'archived' THEN 1 ELSE 0 END) AS pinned,
             SUM(CASE WHEN consolidated = 1 THEN 1 ELSE 0 END) AS consolidated,
             SUM(CASE WHEN status = 'archived' THEN 1 ELSE 0 END) AS archived
      FROM memories`).get();
    return {
      total: Number(row?.total ?? 0),
      pending: Number(row?.pending ?? 0),
      internalized: Number(row?.internalized ?? 0),
      pinned: Number(row?.pinned ?? 0),
      consolidated: Number(row?.consolidated ?? 0),
      archived: Number(row?.archived ?? 0),
    };
  }

  getMemory(id) {
    if (typeof id !== 'string' || id === '') return null;
    return mapMemory(this.db.prepare('SELECT * FROM memories WHERE id = ?').get(id));
  }

  /**
   * Insert a new memory. Defaults match the table defaults (pending).
   * @param {object} input
   */
  createMemory(input, { now = Date.now(), id } = {}) {
    const summary = String(input.summary ?? '').trim();
    if (!summary) throw new Error('summary is required');
    const detail = String(input.detail ?? '');
    const category = normalizeCategory(input.category);
    const statusInfo = normalizeStatus(input.status ?? 'pending', 'pending');
    const pinned = input.pinned !== undefined ? Boolean(input.pinned) : Boolean(statusInfo.pinned);
    const status = pinned ? 'internalized' : statusInfo.status;
    const memoryId = id || input.id || generateMemoryId(now);
    const at = nowIso(now);
    const importance = normalizeImportance(input.importance);
    const mentions = normalizeMentions(input.mentions);
    let strength = normalizeStrength(input.strength);
    if (pinned) strength = Math.max(strength, PINNED_MIN_STRENGTH);
    const entities = normalizeEntities(input.entities);
    const consolidated = Boolean(input.consolidated);
    const sourceIds = normalizeSourceIds(input.sourceIds);
    this.db.prepare(`
      INSERT INTO memories (id, summary, detail, category, status, pinned, sensitive, confirmations,
        created_at, updated_at, last_used_at, queries_json, history_json, version,
        importance, mentions, strength, entities_json, consolidated, source_ids_json)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).run(
      memoryId, summary.slice(0, 4000), detail.slice(0, 40000), category, status, pinned ? 1 : 0,
      input.sensitive ? 1 : 0, Number.isInteger(input.confirmations) ? input.confirmations : 0,
      at, at, input.lastUsedAt ?? at, JSON.stringify(normalizeQueries(input.queries)),
      JSON.stringify(Array.isArray(input.history) ? input.history.map(String) : []),
      input.version ?? null,
      importance, mentions, strength, JSON.stringify(entities), consolidated ? 1 : 0,
      JSON.stringify(sourceIds),
    );
    return this.getMemory(memoryId);
  }

  /**
   * Update an existing memory with a partial patch (manual edit).
   * Returns the updated memory, or null when the id does not exist.
   */
  updateMemory(id, patch, { now = Date.now() } = {}) {
    const existing = this.getMemory(id);
    if (!existing) return null;
    const summary = patch.summary !== undefined ? String(patch.summary).trim() : existing.summary;
    if (!summary) throw new Error('summary is required');
    const detail = patch.detail !== undefined ? String(patch.detail) : existing.detail;
    const category = patch.category !== undefined ? normalizeCategory(patch.category) : existing.category;
    let status = existing.storedStatus;
    let pinned = existing.pinned;
    if (patch.pinned !== undefined) pinned = Boolean(patch.pinned);
    if (patch.status !== undefined) {
      const info = normalizeStatus(patch.status, existing.storedStatus);
      status = info.status;
      if (info.pinned !== undefined) pinned = info.pinned;
    }
    if (status === 'archived') pinned = false;
    if (pinned) status = 'internalized';
    const queries = patch.queries !== undefined ? normalizeQueries(patch.queries) : existing.queries;
    const history = patch.history !== undefined ? patch.history.map(String) : existing.history;
    const sensitive = patch.sensitive !== undefined ? Boolean(patch.sensitive) : existing.sensitive;
    const confirmations = Number.isInteger(patch.confirmations) ? patch.confirmations : existing.confirmations;
    const importance = patch.importance !== undefined ? normalizeImportance(patch.importance) : existing.importance;
    const mentions = patch.mentions !== undefined ? normalizeMentions(patch.mentions) : existing.mentions;
    let strength = patch.strength !== undefined ? normalizeStrength(patch.strength) : existing.strength;
    if (pinned) strength = Math.max(strength, PINNED_MIN_STRENGTH);
    const entities = patch.entities !== undefined ? normalizeEntities(patch.entities) : existing.entities;
    const sourceIds = patch.sourceIds !== undefined ? normalizeSourceIds(patch.sourceIds) : existing.sourceIds;
    const contentChanged = summary !== existing.summary || detail !== existing.detail || category !== existing.category
      || status !== existing.storedStatus || pinned !== existing.pinned || sensitive !== existing.sensitive
      || importance !== existing.importance || strength !== existing.strength
      || queries.join('\n') !== existing.queries.join('\n')
      || entities.join('\n') !== existing.entities.join('\n');
    // Any content change invalidates the previous consolidation until the next
    // successful training run marks the memory again.
    const consolidated = contentChanged
      ? false
      : (patch.consolidated !== undefined ? Boolean(patch.consolidated) : existing.consolidated);
    const version = patch.version !== undefined ? patch.version : (contentChanged ? null : existing.version);
    const lastUsedAt = patch.lastUsedAt !== undefined ? patch.lastUsedAt : existing.lastUsedAt;
    this.db.prepare(`
      UPDATE memories SET summary = ?, detail = ?, category = ?, status = ?, pinned = ?, sensitive = ?,
        confirmations = ?, updated_at = ?, last_used_at = ?, queries_json = ?, history_json = ?, version = ?,
        importance = ?, mentions = ?, strength = ?, entities_json = ?, consolidated = ?, source_ids_json = ?
      WHERE id = ?`).run(
      summary.slice(0, 4000), detail.slice(0, 40000), category, status, pinned ? 1 : 0,
      sensitive ? 1 : 0, confirmations, nowIso(now), lastUsedAt,
      JSON.stringify(queries), JSON.stringify(history.slice(-100)), version,
      importance, mentions, strength, JSON.stringify(entities), consolidated ? 1 : 0,
      JSON.stringify(sourceIds), id,
    );
    return this.getMemory(id);
  }

  /**
   * Apply a digest `update` to an existing memory: append the old summary to
   * history, bump confirmations and apply the computed status.
   */
  updateFromDigest(id, patch, { now = Date.now() } = {}) {
    const existing = this.getMemory(id);
    if (!existing) return null;
    const history = [...existing.history, existing.summary].slice(-100);
    const queries = normalizeQueries([...(existing.queries || []), ...(patch.queries || [])]);
    return this.updateMemory(id, {
      summary: patch.summary,
      detail: patch.detail,
      category: patch.category,
      status: patch.status,
      sensitive: patch.sensitive,
      queries,
      history,
      confirmations: existing.confirmations + 1,
      importance: patch.importance,
      entities: patch.entities,
    }, { now });
  }

  setPinned(id, pinned, { now = Date.now() } = {}) {
    const existing = this.getMemory(id);
    if (!existing) return null;
    const status = pinned ? 'internalized' : existing.storedStatus;
    return this.updateMemory(id, { pinned: Boolean(pinned), status }, { now });
  }

  /** Pending -> internalized. Idempotent for already internalized rows. */
  confirmMemory(id, { now = Date.now() } = {}) {
    const existing = this.getMemory(id);
    if (!existing) return null;
    if (existing.storedStatus === 'internalized') return existing;
    return this.updateMemory(id, {
      status: 'internalized',
      confirmations: existing.confirmations + 1,
    }, { now });
  }

  deleteMemory(id) {
    const result = this.db.prepare('DELETE FROM memories WHERE id = ?').run(id);
    return Number(result.changes ?? 0) > 0;
  }

  /**
   * Reinforce an existing memory (digest `reinforce`): mentions += 1,
   * strength += 0.5 (capped at 5.0), last_used_at = now (spec §4.2).
   * Archived memories are not revived.
   */
  reinforceMemory(id, { now = Date.now() } = {}) {
    const existing = this.getMemory(id);
    if (!existing || existing.storedStatus === 'archived') return null;
    const mentions = existing.mentions + 1;
    let strength = Math.min(MAX_STRENGTH, existing.strength + REINFORCE_STRENGTH_STEP);
    if (existing.pinned) strength = Math.max(strength, PINNED_MIN_STRENGTH);
    const at = nowIso(now);
    this.db.prepare('UPDATE memories SET mentions = ?, strength = ?, last_used_at = ?, updated_at = ?, consolidated = 0 WHERE id = ?')
      .run(mentions, strength, at, at, id);
    return this.getMemory(id);
  }

  /**
   * Consolidate several memories into one higher-level memory and archive the
   * sources (spec §4.2/§4.3). Sources stay in the ledger (status `archived`,
   * not trained again) and their ids are retained on the new memory.
   * @returns {object|null} the new memory, or null when no source exists
   */
  consolidateMemories(input, { now = Date.now(), id } = {}) {
    const sourceIds = normalizeSourceIds(input.sourceIds ?? input.source_ids);
    if (!sourceIds.length) return null;
    const sources = sourceIds.map((sourceId) => this.getMemory(sourceId))
      .filter((memory) => memory && memory.storedStatus !== 'archived');
    if (!sources.length) return null;
    const at = nowIso(now);
    let created = null;
    transaction(this.db, () => {
      created = this.createMemory({
        summary: input.summary,
        detail: input.detail ?? '',
        category: input.category,
        // Sleep consolidation produces an internalized memory unless the caller
        // (digest merge write mode) explicitly asks for pending.
        status: input.status ?? 'internalized',
        pinned: input.pinned,
        sensitive: input.sensitive,
        queries: input.queries,
        history: input.history,
        importance: input.importance,
        entities: input.entities,
        strength: input.strength,
        consolidated: false,
        sourceIds: sources.map((source) => source.id),
      }, { now, id });
      const stmt = this.db.prepare(`
        UPDATE memories SET status = 'archived', pinned = 0, consolidated = 0,
          history_json = ?, updated_at = ? WHERE id = ?`);
      for (const source of sources) {
        const history = [...source.history, `archived: consolidated into ${created.id}`].slice(-100);
        stmt.run(JSON.stringify(history), at, source.id);
      }
    });
    return created;
  }

  /**
   * Ebbinghaus decay before each sleep consolidation (spec §4.3.1).
   * Non-pinned memories older than 1 day since last use:
   *   strength = max(0.05, strength * exp(-days / 30.0))
   * Pinned memories are immune and locked at strength >= 3.0.
   * `lastDecayAt` makes repeated calls at the same time idempotent and lets
   * decay compound across sleep cycles.
   */
  decayMemories({ now = Date.now() } = {}) {
    const previousRaw = this.getSetting('lastDecayAt', null);
    const previous = previousRaw ? Date.parse(previousRaw) : NaN;
    const previousMs = Number.isFinite(previous) ? previous : 0;
    const rows = this.db.prepare('SELECT * FROM memories').all();
    let decayed = 0;
    let locked = 0;
    transaction(this.db, () => {
      const stmt = this.db.prepare('UPDATE memories SET strength = ? WHERE id = ?');
      for (const row of rows) {
        const current = normalizeStrength(row.strength);
        if (row.pinned) {
          if (current < PINNED_MIN_STRENGTH) {
            stmt.run(PINNED_MIN_STRENGTH, row.id);
            locked += 1;
          }
          continue;
        }
        if (row.status === 'archived') continue;
        const used = Date.parse(row.last_used_at || row.created_at || row.updated_at || '');
        const base = Math.max(Number.isFinite(used) ? used : 0, previousMs);
        if (!base) continue;
        const days = (now - base) / 86400000;
        if (days <= DECAY_GRACE_DAYS) continue;
        const next = Math.max(DECAY_FLOOR, current * Math.exp(-days / DECAY_DAYS));
        if (Math.abs(next - current) < 1e-12) continue;
        stmt.run(next, row.id);
        decayed += 1;
      }
    });
    this.setSetting('lastDecayAt', nowIso(now));
    return { decayed, locked, at: nowIso(now) };
  }

  /**
   * Memories eligible for the train job: internalized AND past the entry gate
   * (pinned, or importance>=3 && strength>=0.6, or mentions>=2 && strength>=0.6).
   */
  trainableMemories() {
    return this.db.prepare("SELECT * FROM memories WHERE status = 'internalized'")
      .all().map(mapMemory)
      .filter(isTrainableMemory)
      .sort((a, b) => (Number(b.pinned) - Number(a.pinned))
        || (b.strength - a.strength)
        || (b.updatedAt < a.updatedAt ? -1 : b.updatedAt > a.updatedAt ? 1 : 0)
        || (a.id < b.id ? 1 : a.id > b.id ? -1 : 0));
  }

  /**
   * Mark memories as consolidated into the current weights after a successful
   * training run (spec §4.3). Status is preserved (internalized).
   */
  markConsolidated(ids, { now = Date.now() } = {}) {
    const list = Array.isArray(ids) ? ids.filter((id) => typeof id === 'string') : [];
    if (!list.length) return 0;
    let changed = 0;
    transaction(this.db, () => {
      const stmt = this.db.prepare("UPDATE memories SET consolidated = 1, updated_at = ? WHERE id = ? AND status = 'internalized' AND consolidated = 0");
      for (const id of list) changed += Number(stmt.run(nowIso(now), id).changes ?? 0);
    });
    return changed;
  }

  markInternalized(ids, { now = Date.now() } = {}) {
    const list = Array.isArray(ids) ? ids.filter((id) => typeof id === 'string') : [];
    if (!list.length) return 0;
    let changed = 0;
    transaction(this.db, () => {
      const stmt = this.db.prepare("UPDATE memories SET status = 'internalized', updated_at = ? WHERE id = ? AND status != 'internalized'");
      for (const id of list) changed += Number(stmt.run(nowIso(now), id).changes ?? 0);
    });
    return changed;
  }

  /** Record that these memories were included in snapshot `version`. */
  setMemoriesVersion(ids, version, { now = Date.now() } = {}) {
    const list = Array.isArray(ids) ? ids.filter((id) => typeof id === 'string') : [];
    if (!list.length) return 0;
    let changed = 0;
    transaction(this.db, () => {
      const stmt = this.db.prepare('UPDATE memories SET version = ?, updated_at = ? WHERE id = ?');
      for (const id of list) changed += Number(stmt.run(version, nowIso(now), id).changes ?? 0);
    });
    return changed;
  }

  /** True when an internalized memory is not part of the latest snapshot. */
  hasDirtyMemories() {
    const rows = this.db.prepare("SELECT * FROM memories WHERE status = 'internalized'").all()
      .map(mapMemory).filter(isTrainableMemory);
    if (rows.length === 0) return false;
    if (this.listSnapshots().length === 0) return rows.some((row) => row.version === null || row.version === undefined);
    const latest = formatVersion(this.maxVersion());
    return rows.some((row) => row.version !== latest);
  }

  /** Replace all memories (used by rollback and snapshot import). */
  replaceMemories(memories, { now = Date.now() } = {}) {
    if (!Array.isArray(memories)) throw new Error('memories must be an array');
    transaction(this.db, () => {
      this.db.prepare('DELETE FROM memories').run();
      for (const raw of memories) {
        if (!raw || typeof raw !== 'object') continue;
        const id = typeof raw.id === 'string' && raw.id ? raw.id : generateMemoryId(now);
        const summary = String(raw.summary ?? '').trim();
        if (!summary) continue;
        const statusInfo = normalizeStatus(raw.status ?? 'pending', 'pending');
        let pinned = raw.pinned !== undefined ? Boolean(raw.pinned) : Boolean(statusInfo.pinned);
        let status = pinned ? 'internalized' : statusInfo.status;
        if (status === 'archived') pinned = false;
        let strength = normalizeStrength(raw.strength);
        if (pinned) strength = Math.max(strength, PINNED_MIN_STRENGTH);
        const createdAt = typeof raw.createdAt === 'string' ? raw.createdAt : (typeof raw.created_at === 'string' ? raw.created_at : nowIso(now));
        const updatedAt = typeof raw.updatedAt === 'string' ? raw.updatedAt : (typeof raw.updated_at === 'string' ? raw.updated_at : createdAt);
        this.db.prepare(`
          INSERT OR REPLACE INTO memories (id, summary, detail, category, status, pinned, sensitive, confirmations,
            created_at, updated_at, last_used_at, queries_json, history_json, version,
            importance, mentions, strength, entities_json, consolidated, source_ids_json)
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).run(
          id, summary.slice(0, 4000), String(raw.detail ?? '').slice(0, 40000), normalizeCategory(raw.category), status,
          pinned ? 1 : 0, raw.sensitive ? 1 : 0, Number.isInteger(raw.confirmations) ? raw.confirmations : 0,
          createdAt, updatedAt, raw.lastUsedAt ?? raw.last_used_at ?? null,
          JSON.stringify(normalizeQueries(raw.queries)), JSON.stringify(Array.isArray(raw.history) ? raw.history.map(String) : []),
          raw.version ?? null,
          normalizeImportance(raw.importance), normalizeMentions(raw.mentions), strength,
          JSON.stringify(normalizeEntities(raw.entities)), raw.consolidated ? 1 : 0,
          JSON.stringify(normalizeSourceIds(raw.sourceIds ?? raw.source_ids)),
        );
      }
    });
  }

  // ------------------------------------------------------------- pending turns

  addTurn({ sessionId = null, role, content, createdAt } = {}, { now = Date.now() } = {}) {
    if (role !== 'user' && role !== 'assistant') throw new Error('role must be user or assistant');
    const text = String(content ?? '').trim();
    if (!text) return null;
    const result = this.db.prepare('INSERT INTO pending_turns (session_id, role, content, created_at, captured, job_id) VALUES (?, ?, ?, ?, 0, NULL)')
      .run(sessionId === null || sessionId === undefined ? null : String(sessionId), role, text, createdAt || nowIso(now));
    return Number(result.lastInsertRowid);
  }

  listTurns({ captured = undefined, limit = 1000 } = {}) {
    const safeLimit = Math.max(1, Math.min(100000, Number(limit) || 1000));
    const rows = captured === undefined
      ? this.db.prepare('SELECT * FROM pending_turns ORDER BY id ASC LIMIT ?').all(safeLimit)
      : this.db.prepare('SELECT * FROM pending_turns WHERE captured = ? ORDER BY id ASC LIMIT ?').all(captured ? 1 : 0, safeLimit);
    return rows.map((row) => ({
      id: row.id, sessionId: row.session_id, role: row.role, content: row.content,
      createdAt: row.created_at, captured: Boolean(row.captured), jobId: row.job_id,
    }));
  }

  uncapturedTurns(limit = 500) {
    return this.listTurns({ captured: false, limit });
  }

  countUncapturedTurns() {
    const row = this.db.prepare('SELECT COUNT(*) AS n FROM pending_turns WHERE captured = 0').get();
    return Number(row?.n ?? 0);
  }

  markTurnsCaptured(jobId, { now = Date.now() } = {}) {
    const result = this.db.prepare('UPDATE pending_turns SET captured = 1, job_id = ? WHERE captured = 0').run(jobId ?? null);
    return Number(result.changes ?? 0);
  }

  markTurnsCapturedByIds(ids, jobId) {
    const list = Array.isArray(ids) ? ids : [];
    if (!list.length) return 0;
    let changed = 0;
    transaction(this.db, () => {
      const stmt = this.db.prepare('UPDATE pending_turns SET captured = 1, job_id = ? WHERE id = ? AND captured = 0');
      for (const id of list) changed += Number(stmt.run(jobId ?? null, id).changes ?? 0);
    });
    return changed;
  }

  /** Delete the oldest captured turns so the table never grows unbounded. */
  pruneTurns(maxStored = 5000) {
    const limit = Math.max(10, Number(maxStored) || 5000);
    const row = this.db.prepare('SELECT COUNT(*) AS n FROM pending_turns').get();
    const count = Number(row?.n ?? 0);
    if (count <= limit) return 0;
    const excess = count - limit;
    const result = this.db.prepare(`
      DELETE FROM pending_turns WHERE id IN (
        SELECT id FROM pending_turns WHERE captured = 1 ORDER BY id ASC LIMIT ?
      )`).run(excess);
    return Number(result.changes ?? 0);
  }

  latestTurnAt() {
    const row = this.db.prepare('SELECT MAX(created_at) AS at FROM pending_turns').get();
    return row?.at ?? null;
  }

  // ------------------------------------------------------------------ snapshots

  insertSnapshot({ version, path: snapshotPath, bytes = null, createdAt, reason = 'train', metrics = null, ledger = null, note = null }, { now = Date.now() } = {}) {
    const at = createdAt || nowIso(now);
    this.db.prepare(`
      INSERT OR REPLACE INTO snapshots (version, path, bytes, created_at, reason, metrics_json, ledger_json, note)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)`).run(
      version, snapshotPath, bytes ?? null, at, reason,
      metrics ? JSON.stringify(metrics) : null,
      ledger ? JSON.stringify(ledger) : null, note,
    );
    return this.getSnapshot(version, { withLedger: false });
  }

  getSnapshot(version, { withLedger = true } = {}) {
    const row = this.db.prepare('SELECT * FROM snapshots WHERE version = ?').get(String(version));
    if (!row) return null;
    const snapshot = {
      version: row.version, path: row.path, bytes: row.bytes === null ? null : Number(row.bytes),
      createdAt: row.created_at, reason: row.reason, metrics: parseJson(row.metrics_json, null),
      note: row.note ?? null, hasLedger: Boolean(row.ledger_json),
    };
    if (withLedger) snapshot.ledger = parseJson(row.ledger_json, null);
    return snapshot;
  }

  listSnapshots() {
    return this.db.prepare('SELECT version, path, bytes, created_at, reason, metrics_json, note, ledger_json FROM snapshots ORDER BY created_at DESC, version DESC')
      .all().map((row) => ({
        version: row.version, path: row.path, bytes: row.bytes === null ? null : Number(row.bytes),
        createdAt: row.created_at, reason: row.reason, metrics: parseJson(row.metrics_json, null),
        note: row.note ?? null, hasLedger: Boolean(row.ledger_json),
      }));
  }

  maxVersion() {
    let max = 0;
    for (const snapshot of this.listSnapshots()) {
      const number = versionNumber(snapshot.version);
      if (number > max) max = number;
    }
    return max;
  }

  nextVersion() {
    return formatVersion(this.maxVersion() + 1);
  }

  deleteSnapshot(version) {
    const result = this.db.prepare('DELETE FROM snapshots WHERE version = ?').run(String(version));
    return Number(result.changes ?? 0) > 0;
  }

  /** Ledger export shape per CONTRACT.md §4.4. */
  exportLedger(version, { now = Date.now() } = {}) {
    return {
      version: version ?? null,
      memories: this.listMemories(),
      snapshots: this.listSnapshots(),
      exported_at: nowIso(now),
    };
  }

  // ------------------------------------------------------------------- settings

  getSetting(key, fallback = null) {
    const row = this.db.prepare('SELECT value FROM settings WHERE key = ?').get(String(key));
    if (!row) return fallback;
    return parseJson(row.value, fallback);
  }

  setSetting(key, value) {
    this.db.prepare('INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value')
      .run(String(key), JSON.stringify(value ?? null));
  }

  getAllSettings() {
    const out = {};
    for (const row of this.db.prepare('SELECT key, value FROM settings').all()) {
      out[row.key] = parseJson(row.value, null);
    }
    return out;
  }

  // --------------------------------------------------------------------- events

  addEvent(type, detail = null, { now = Date.now() } = {}) {
    const text = detail === null || detail === undefined ? null : JSON.stringify(detail);
    const result = this.db.prepare('INSERT INTO events (at, type, detail) VALUES (?, ?, ?)')
      .run(nowIso(now), String(type), text);
    return Number(result.lastInsertRowid);
  }

  listEvents(limit = 50) {
    const safeLimit = Math.max(1, Math.min(1000, Number(limit) || 50));
    return this.db.prepare('SELECT * FROM events ORDER BY id DESC LIMIT ?').all(safeLimit)
      .map((row) => ({ id: row.id, at: row.at, type: row.type, detail: parseJson(row.detail, row.detail ?? null) }));
  }

  /** Number of completed sleep cycles (v4 sleep_finished events, or legacy train_done). */
  countSleeps() {
    const n = (type) => Number(this.db.prepare('SELECT COUNT(*) AS n FROM events WHERE type = ?').get(type)?.n ?? 0);
    return Math.max(n('sleep_finished'), n('train_done'));
  }

  /** Clear personal memories and pending turns (used by Reset to Bootstrap v0). */
  clearPersonalMemories() {
    return transaction(this.db, () => {
      const memRes = this.db.prepare('DELETE FROM memories').run();
      const turnRes = this.db.prepare('DELETE FROM pending_turns').run();
      return {
        memoriesCleared: Number(memRes.changes ?? 0),
        turnsCleared: Number(turnRes.changes ?? 0),
      };
    });
  }

  /**
   * Dashboard statistics aggregation (V4_GATEWAY_REFACTOR_SPEC §4.4):
   * - todayCollectedCount / todayTurnsCount
   * - lastSleep { startedAt, finishedAt, durationMs, version, ok, reason }
   * - avgSleepDurationMs (average of last N=30 sleep cycles)
   * - pendingBrainCount & pendingBrainItems (consolidated = 0, not archived)
   */
  getDashboardStats({ now = Date.now(), sleepWindow = 30 } = {}) {
    const dt = new Date(now);
    const dayStart = new Date(dt.getFullYear(), dt.getMonth(), dt.getDate()).toISOString();

    const todayMemRow = this.db.prepare(
      'SELECT COUNT(*) AS n FROM memories WHERE created_at >= ?',
    ).get(dayStart);
    const todayTurnRow = this.db.prepare(
      'SELECT COUNT(*) AS n FROM pending_turns WHERE created_at >= ?',
    ).get(dayStart);

    const safeWindow = Math.max(1, Math.min(200, Number(sleepWindow) || 30));
    const sleepRows = this.db.prepare(
      "SELECT at, type, detail FROM events WHERE type IN ('sleep_finished', 'train_finished') ORDER BY id DESC LIMIT ?",
    ).all(safeWindow * 2);

    const sleepRecords = [];
    for (const row of sleepRows) {
      const detail = parseJson(row.detail, {});
      if (!detail || typeof detail !== 'object') continue;
      const durationMs = Number(detail.durationMs ?? detail.elapsedMs ?? (detail.elapsed_s ? detail.elapsed_s * 1000 : NaN));
      const finishedAt = detail.finishedAt || row.at;
      const startedAt = detail.startedAt || (Number.isFinite(durationMs) && finishedAt
        ? new Date(Date.parse(finishedAt) - durationMs).toISOString()
        : null);
      sleepRecords.push({
        startedAt,
        finishedAt,
        durationMs: Number.isFinite(durationMs) && durationMs >= 0 ? Math.round(durationMs) : null,
        version: detail.version ?? null,
        ok: detail.ok !== false,
        reason: detail.reason ?? null,
      });
      if (sleepRecords.length >= safeWindow) break;
    }

    const lastSleep = sleepRecords[0] || null;
    const validDurations = sleepRecords.map((r) => r.durationMs).filter((d) => Number.isFinite(d) && d >= 0);
    const avgSleepDurationMs = validDurations.length > 0
      ? Math.round(validDurations.reduce((a, b) => a + b, 0) / validDurations.length)
      : null;

    const allMemories = this.listMemories();
    const pendingBrainItems = allMemories
      .filter((m) => !m.consolidated && m.storedStatus !== 'archived')
      .map((m) => {
        const reason = memoryGateReason(m);
        return {
          id: m.id,
          summary: m.summary,
          detail: m.detail,
          category: m.category,
          status: m.status,
          storedStatus: m.storedStatus,
          pinned: m.pinned,
          importance: m.importance,
          mentions: m.mentions,
          strength: m.strength,
          consolidated: m.consolidated,
          createdAt: m.createdAt,
          updatedAt: m.updatedAt,
          entryGatePass: reason !== null,
          entryGateReason: reason,
        };
      });

    return {
      todayCollectedCount: Number(todayMemRow?.n ?? 0),
      todayTurnsCount: Number(todayTurnRow?.n ?? 0),
      lastSleep,
      avgSleepDurationMs,
      sleepSampleCount: validDurations.length,
      pendingBrainCount: pendingBrainItems.length,
      pendingBrainReadyCount: pendingBrainItems.filter((m) => m.entryGatePass).length,
      pendingBrainItems,
    };
  }
}

export { CATEGORIES };
