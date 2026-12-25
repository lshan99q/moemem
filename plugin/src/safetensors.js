/**
 * Minimal safetensors header validation (CONTRACT.md §1, §4.4).
 * Used when importing a snapshot; we only need to validate structure and the
 * `metadata.format === 'moemem-1'` marker, not to decode tensors.
 */
import fs from 'node:fs';
import path from 'node:path';
import { ApiError } from './errors.js';

export const MOEMEM_FORMAT = 'moemem-1';
const MAX_HEADER_BYTES = 100 * 1024 * 1024;
const DTYPE_SIZES = { F64: 8, F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, I16: 2, I8: 1, U64: 8, U32: 4, U16: 2, U8: 1, BOOL: 1, F8_E4M3: 1, F8_E5M2: 1 };

/**
 * Parse and validate a safetensors buffer.
 * @param {Buffer|Uint8Array} buffer
 * @param {{requireMoemem?: boolean}} [options]
 */
export function parseSafetensors(buffer, { requireMoemem = false } = {}) {
  const bytes = Buffer.isBuffer(buffer) ? buffer : Buffer.from(buffer);
  if (bytes.length < 8) throw new ApiError(400, 'invalid safetensors: file too short');
  const headerSize = Number(bytes.readBigUInt64LE(0));
  if (!Number.isSafeInteger(headerSize) || headerSize <= 0 || headerSize > MAX_HEADER_BYTES) {
    throw new ApiError(400, 'invalid safetensors: bad header length');
  }
  if (8 + headerSize > bytes.length) throw new ApiError(400, 'invalid safetensors: header exceeds file size');

  let header;
  try {
    header = JSON.parse(bytes.subarray(8, 8 + headerSize).toString('utf8'));
  } catch {
    throw new ApiError(400, 'invalid safetensors: header is not valid JSON');
  }
  if (!header || typeof header !== 'object' || Array.isArray(header)) {
    throw new ApiError(400, 'invalid safetensors: header must be an object');
  }

  const dataLength = bytes.length - 8 - headerSize;
  const metadata = header.__metadata__ && typeof header.__metadata__ === 'object' ? header.__metadata__ : {};
  const tensors = {};
  const spans = [];
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    if (!info || typeof info !== 'object') throw new ApiError(400, `invalid safetensors: tensor ${name} entry`);
    const { dtype, shape, data_offsets: offsets } = info;
    if (typeof dtype !== 'string' || !Array.isArray(shape) || !Array.isArray(offsets) || offsets.length !== 2) {
      throw new ApiError(400, `invalid safetensors: tensor ${name} malformed`);
    }
    const [start, end] = offsets;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start || end > dataLength) {
      throw new ApiError(400, `invalid safetensors: tensor ${name} offsets out of range`);
    }
    const elements = shape.reduce((acc, dim) => acc * (Number.isInteger(dim) && dim >= 0 ? dim : NaN), 1);
    const size = DTYPE_SIZES[dtype];
    if (Number.isFinite(elements) && size !== undefined && elements * size !== end - start) {
      throw new ApiError(400, `invalid safetensors: tensor ${name} byte size mismatch`);
    }
    tensors[name] = { dtype, shape, dataOffsets: [start, end] };
    spans.push([start, end]);
  }
  spans.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < spans.length; i += 1) {
    if (spans[i][0] < spans[i - 1][1]) throw new ApiError(400, 'invalid safetensors: overlapping tensor data');
  }

  if (requireMoemem && metadata.format !== MOEMEM_FORMAT) {
    throw new ApiError(400, `invalid moemem snapshot: metadata.format must be ${MOEMEM_FORMAT}`);
  }

  return { header, metadata, tensors, dataLength, headerSize, bytes: bytes.length };
}

/** Read and validate a safetensors file from disk. */
export function readSafetensorsFile(filePath, options = {}) {
  let buffer;
  try {
    buffer = fs.readFileSync(filePath);
  } catch (error) {
    if (error && (error.code === 'ENOENT' || error.code === 'ENOTDIR')) throw new ApiError(404, `safetensors file not found: ${filePath}`);
    throw new ApiError(400, `cannot read safetensors file: ${error.message}`);
  }
  return parseSafetensors(buffer, options);
}

/**
 * Write an all-zero moemem snapshot with the same tensor geometry/metadata as
 * sourcePath. Used by the context_fallback recall mode ("zero weights, context
 * only") without needing Python safetensors in the plugin runtime.
 */
export function zeroSafetensorsFile(sourcePath, destPath) {
  const parsed = readSafetensorsFile(sourcePath, { requireMoemem: true });
  const header = {};
  for (const [name, info] of Object.entries(parsed.header)) {
    if (name === '__metadata__') continue;
    header[name] = { dtype: info.dtype, shape: info.shape, data_offsets: info.data_offsets };
  }
  header.__metadata__ = { ...parsed.metadata };
  const headerBytes = Buffer.from(JSON.stringify(header), 'utf8');
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(headerBytes.length), 0);
  const data = Buffer.alloc(parsed.dataLength);
  const out = Buffer.concat([prefix, headerBytes, data]);
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  const tmp = `${destPath}.tmp-${process.pid}-${Date.now()}`;
  fs.writeFileSync(tmp, out);
  fs.renameSync(tmp, destPath);
  return { path: destPath, bytes: out.length, tensors: Object.keys(parsed.tensors) };
}

/** Validate a ledger export payload ({version, memories, snapshots, exported_at}). */
export function validateLedgerExport(ledger, { requireMemories = true } = {}) {
  if (!ledger || typeof ledger !== 'object' || Array.isArray(ledger)) {
    throw new ApiError(400, 'invalid ledger: must be an object');
  }
  if (requireMemories && !Array.isArray(ledger.memories)) {
    throw new ApiError(400, 'invalid ledger: memories must be an array');
  }
  if (ledger.memories !== undefined && !Array.isArray(ledger.memories)) {
    throw new ApiError(400, 'invalid ledger: memories must be an array');
  }
  for (const memory of ledger.memories || []) {
    if (!memory || typeof memory !== 'object' || typeof memory.summary !== 'string' || !memory.summary.trim()) {
      throw new ApiError(400, 'invalid ledger: every memory needs a summary');
    }
  }
  return ledger;
}
