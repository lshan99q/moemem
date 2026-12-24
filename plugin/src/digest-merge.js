/**
 * Digest result merging (CONTRACT.md §4.4): add/update/discard with write
 * modes auto/confirm/mixed, category normalization and history retention.
 */
import { WRITE_MODES, normalizeCategory } from './config.js';

export function normalizeDigestItems(digest) {
  const source = Array.isArray(digest) ? digest : (digest && Array.isArray(digest.items) ? digest.items : []);
  const items = [];
  for (const raw of source) {
    if (!raw || typeof raw !== 'object') continue;
    const action = raw.action;
    if (action !== 'add' && action !== 'update' && action !== 'discard') continue;
    const summary = typeof raw.summary === 'string' ? raw.summary.trim() : '';
    const detail = typeof raw.detail === 'string' ? String(raw.detail) : '';
    const id = typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : null;
    if (action !== 'discard' && !summary) continue;
    if ((action === 'update' || action === 'discard') && !id) continue;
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
      majorChange: Boolean(raw.major_change),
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
      }, { now });
      result.updated.push(memory);
      if (status === 'pending') result.pending += 1; else result.internalized += 1;
      ledger.addEvent('digest_update', { id: memory.id, status, jobId }, { now });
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
    discarded: result.discarded.length,
    skipped: result.skipped.length,
    pending: result.pending,
    internalized: result.internalized,
  }, { now });

  return result;
}
