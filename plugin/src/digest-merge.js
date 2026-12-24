/**
 * Digest result merging (CONTRACT.md §4.4, V2_UPGRADE_SPEC §4.2/§4.3):
 * add/update/reinforce/consolidate/discard with write modes auto/confirm/mixed,
 * category normalization, history retention and hippocampus consolidation.
 */
import { WRITE_MODES, normalizeCategory } from './config.js';
import { normalizeEntities, normalizeImportance } from './ledger.js';

export const DIGEST_ACTIONS = ['add', 'update', 'reinforce', 'consolidate', 'discard'];

function normalizeSourceIds(value) {
  if (!Array.isArray(value)) return [];
  const seen = new Set();
  const out = [];
  for (const raw of value) {
    if (typeof raw !== 'string') continue;
    const id = raw.trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    out.push(id);
    if (out.length >= 64) break;
  }
  return out;
}

export function normalizeDigestItems(digest) {
  const source = Array.isArray(digest) ? digest : (digest && Array.isArray(digest.items) ? digest.items : []);
  const items = [];
  for (const raw of source) {
    if (!raw || typeof raw !== 'object') continue;
    const action = raw.action;
    if (!DIGEST_ACTIONS.includes(action)) continue;
    const summary = typeof raw.summary === 'string' ? raw.summary.trim() : '';
    const detail = typeof raw.detail === 'string' ? String(raw.detail) : '';
    const id = typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : null;
    const sourceIds = normalizeSourceIds(raw.source_ids ?? raw.sourceIds);
    if (action === 'add' || action === 'update') {
      if (!summary) continue;
    }
    if (action === 'update' || action === 'reinforce' || action === 'discard') {
      if (!id) continue;
    }
    if (action === 'consolidate' && (!summary || !sourceIds.length)) continue;
    const queries = Array.isArray(raw.queries)
      ? raw.queries.filter((q) => typeof q === 'string' && q.trim()).map((q) => q.trim())
      : [];
    items.push({
      action,
      id,
      summary,
      detail,
      category: normalizeCategory(raw.category),
      sensitive: Boolean(raw.sensitive),
      majorChange: Boolean(raw.major_change ?? raw.majorChange),
      importance: raw.importance === undefined || raw.importance === null ? undefined : normalizeImportance(raw.importance),
      entities: Array.isArray(raw.entities) ? normalizeEntities(raw.entities) : undefined,
      sourceIds,
      queries,
      confidence: typeof raw.confidence === 'number' ? raw.confidence : null,
    });
  }
  return items;
}

/**
 * Decide the target status for a new/updated memory under a write mode.
 * @returns {'pending'|'internalized'}
 */
export function resolveWriteStatus(writeMode, { sensitive = false, majorChange = false } = {}) {
  const mode = WRITE_MODES.includes(writeMode) ? writeMode : 'auto';
  if (mode === 'auto') return sensitive ? 'pending' : 'internalized';
  if (mode === 'confirm') return 'pending';
  return sensitive || majorChange ? 'pending' : 'internalized';
}

/**
 * Merge a digest payload into the ledger.
 * @param {import('./ledger.js').Ledger} ledger
 * @param {object|object[]} digest parsed digest result ({items, notes} or items[])
 * @param {{writeMode?: string, now?: number, jobId?: string|null}} [options]
 */
export function mergeDigest(ledger, digest, { writeMode = 'auto', now = Date.now(), jobId = null } = {}) {
  const items = normalizeDigestItems(digest);
  const result = {
    writeMode,
    items: items.length,
    added: [],
    updated: [],
    reinforced: [],
    consolidated: [],
    discarded: [],
    skipped: [],
    pending: 0,
    internalized: 0,
  };

  for (const item of items) {
    if (item.action === 'add') {
      const status = resolveWriteStatus(writeMode, item);
      const memory = ledger.createMemory({
        summary: item.summary,
        detail: item.detail,
        category: item.category,
        status,
        sensitive: item.sensitive,
        queries: item.queries,
        importance: item.importance,
        entities: item.entities,
      }, { now });
      result.added.push(memory);
      if (status === 'pending') result.pending += 1; else result.internalized += 1;
      ledger.addEvent('digest_add', { id: memory.id, status, category: memory.category, jobId }, { now });
      continue;
    }

    if (item.action === 'update') {
      const existing = ledger.getMemory(item.id);
      if (!existing) {
        result.skipped.push({ id: item.id, reason: 'not_found' });
        continue;
      }
      let status;
      if (existing.pinned) {
        status = 'pinned';
      } else if (item.sensitive) {
        // A sensitive update always requires confirmation (CONTRACT §4.4).
        status = 'pending';
      } else {
        status = resolveWriteStatus(writeMode, item);
      }
      const memory = ledger.updateFromDigest(existing.id, {
        summary: item.summary,
        detail: item.detail,
        category: item.category,
        status,
        sensitive: existing.sensitive || item.sensitive,
        queries: item.queries,
        importance: item.importance !== undefined ? item.importance : existing.importance,
        entities: item.entities !== undefined ? item.entities : existing.entities,
      }, { now });
      result.updated.push(memory);
      if (status === 'pending') result.pending += 1; else result.internalized += 1;
      ledger.addEvent('digest_update', { id: memory.id, status, jobId }, { now });
      continue;
    }

    if (item.action === 'reinforce') {
      const memory = ledger.reinforceMemory(item.id, { now });
      if (!memory) {
        result.skipped.push({ id: item.id, reason: 'not_found' });
        continue;
      }
      result.reinforced.push(memory);
      ledger.addEvent('digest_reinforce', { id: memory.id, mentions: memory.mentions, strength: memory.strength, jobId }, { now });
      continue;
    }

    if (item.action === 'consolidate') {
      const status = resolveWriteStatus(writeMode, item);
      const memory = ledger.consolidateMemories({
        summary: item.summary,
        detail: item.detail,
        category: item.category,
        status,
        sensitive: item.sensitive,
        queries: item.queries,
        importance: item.importance,
        entities: item.entities,
        sourceIds: item.sourceIds,
      }, { now });
      if (!memory) {
        result.skipped.push({ id: item.sourceIds.join(','), reason: 'sources_not_found' });
        continue;
      }
      result.consolidated.push(memory);
      if (status === 'pending') result.pending += 1; else result.internalized += 1;
      ledger.addEvent('digest_consolidate', {
        id: memory.id, sources: memory.sourceIds, status, jobId,
      }, { now });
      continue;
    }

    if (item.action === 'discard') {
      const existing = ledger.getMemory(item.id);
      if (!existing) {
        result.skipped.push({ id: item.id, reason: 'not_found' });
        continue;
      }
      ledger.deleteMemory(item.id);
      result.discarded.push(item.id);
      ledger.addEvent('digest_discard', { id: item.id, jobId }, { now });
    }
  }

  ledger.addEvent('digest_merged', {
    jobId,
    writeMode,
    items: result.items,
    added: result.added.length,
    updated: result.updated.length,
    reinforced: result.reinforced.length,
    consolidated: result.consolidated.length,
    discarded: result.discarded.length,
    skipped: result.skipped.length,
    pending: result.pending,
    internalized: result.internalized,
  }, { now });

  return result;
}
