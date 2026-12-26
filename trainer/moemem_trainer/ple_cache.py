"""Compact CPU cache for the 20.48B-param Qwen4 PLE n-gram embedding.

The merged PLE table is 40.96 GB of BF16 rows on a slow disk.  Only a small
fraction of rows are touched by a training corpus, so we build a compact
sorted table for those rows and keep the original mmap as fallback for
unseen (generated) n-grams.  This needs no GPU memory and is bit-exact with
the mmap table.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from torch import nn


def default_ple_cache_paths(raw_path: str) -> tuple[str, str]:
    ids_env = os.environ.get("MOEMEM_PLE_CACHE_IDS")
    table_env = os.environ.get("MOEMEM_PLE_CACHE_TABLE")
    if ids_env and table_env:
        return ids_env, table_env
    return raw_path + ".ids.pt", raw_path + ".compact.bf16"


def default_ple_cache_enabled() -> bool:
    return os.environ.get("MOEMEM_PLE_CACHE", "1").lower() not in {"0", "false", "no", "off"}


def build_ple_compact(
    raw_path: str,
    ids: torch.Tensor,
    out_ids: str,
    out_table: str,
    dim: int = 128,
    chunk_rows: int = 262144,
    log_fn: Any = None,
) -> tuple[str, str]:
    """Read raw BF16 table sequentially once and extract rows `ids`."""
    raw_path = str(raw_path)
    out_ids = str(out_ids)
    out_table = str(out_table)
    ids = torch.as_tensor(ids, dtype=torch.long).reshape(-1)
    if ids.numel() > 1:
        ids = torch.unique(ids, sorted=True)
    ids = ids.contiguous()
    row_bytes = int(dim) * 2
    total_rows = os.path.getsize(raw_path) // row_bytes
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= total_rows):
        raise ValueError(f"PLE ids out of range: [{int(ids.min())}, {int(ids.max())}) vs {total_rows} rows")
    n = ids.numel()
    out = torch.empty((n, int(dim)), dtype=torch.bfloat16)
    out_u8 = out.view(torch.uint8).numpy().reshape(n, row_bytes)
    ids_np = ids.numpy()
    mm = np.memmap(raw_path, dtype=np.uint8, mode="r")
    processed = 0
    for start in range(0, total_rows, int(chunk_rows)):
        end = min(total_rows, start + int(chunk_rows))
        lo = int(np.searchsorted(ids_np, start, side="left"))
        hi = int(np.searchsorted(ids_np, end, side="left"))
        if hi > lo:
            arr = np.asarray(mm[start * row_bytes:end * row_bytes]).reshape(end - start, row_bytes)
            local = ids_np[lo:hi] - start
            out_u8[lo:hi] = arr[local]
        processed = hi
        if log_fn is not None and (start // int(chunk_rows)) % 32 == 0:
            log_fn(f"ple compact scan: {end * row_bytes / 1e9:.1f} GB, kept {processed}/{n}")
    if processed != n:
        raise RuntimeError(f"PLE compact scan kept {processed}/{n} rows")
    del mm
    os.makedirs(os.path.dirname(out_ids) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_table) or ".", exist_ok=True)
    torch.save(ids, out_ids)
    out.contiguous().view(torch.uint8).numpy().tofile(out_table)
    if log_fn is not None:
        log_fn(f"ple compact done: {n} rows -> {out_table}")
    return out_ids, out_table


class CompactNgramEmbedding(nn.Module):
    """Drop-in replacement for the PLE nn.Embedding backed by a compact table."""

    def __init__(self, raw_weight: torch.Tensor, ids: torch.Tensor, table: torch.Tensor, miss_cache_size: int = 200000):
        super().__init__()
        if raw_weight.dtype != torch.bfloat16 or table.dtype != torch.bfloat16:
            raise TypeError("PLE compact cache expects BF16 tensors")
        if table.shape[1] != raw_weight.shape[1]:
            raise ValueError("PLE compact table width mismatch")
        if int(ids.max()) >= raw_weight.shape[0]:
            raise ValueError("PLE compact id out of range")
        object.__setattr__(self, "weight", raw_weight)
        object.__setattr__(self, "ids", ids.long().cpu())
        object.__setattr__(self, "table", table)
        object.__setattr__(self, "num_embeddings", int(raw_weight.shape[0]))
        object.__setattr__(self, "embedding_dim", int(raw_weight.shape[1]))
        remap = torch.full((int(raw_weight.shape[0]),), -1, dtype=torch.int32)
        remap[self.ids] = torch.arange(self.ids.numel(), dtype=torch.int32)
        object.__setattr__(self, "remap", remap)
        object.__setattr__(self, "_miss_cache", {})
        object.__setattr__(self, "_miss_cache_size", int(miss_cache_size))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1)
        if flat.numel() == 0:
            return flat.new_empty((0, self.embedding_dim), dtype=torch.bfloat16).view(*ids.shape, self.embedding_dim)
        flat = flat.long().cpu()
        mapped = self.remap[flat]
        known = mapped >= 0
        out = torch.empty((flat.numel(), self.embedding_dim), dtype=torch.bfloat16)
        if bool(known.any()):
            out[known] = self.table[mapped[known].long()]
        miss = ~known
        if bool(miss.any()):
            miss_ids = flat[miss]
            cache = self._miss_cache
            uniq = torch.unique(miss_ids)
            for rid in uniq.tolist():
                if rid not in cache and len(cache) < self._miss_cache_size:
                    cache[rid] = self.weight[rid].clone()
            rows = []
            for rid in miss_ids.tolist():
                row = cache.get(rid)
                if row is None:
                    row = self.weight[rid].to(torch.bfloat16)
                rows.append(row)
            out[miss] = torch.stack(rows, dim=0) if rows else out[miss]
        return out.view(*ids.shape, self.embedding_dim)


def attach_ple_compact(ngram_embedding: nn.Module, raw_weight: torch.Tensor, ids_path: str, table_path: str):
    ids = torch.load(ids_path, map_location="cpu", weights_only=True)
    if not isinstance(ids, torch.Tensor):
        raise TypeError("PLE cache ids file must contain a tensor")
    n = int(ids.numel())
    row_bytes = int(raw_weight.shape[1]) * 2
    expected = n * row_bytes
    if os.path.getsize(table_path) != expected:
        raise ValueError(f"PLE compact table size {os.path.getsize(table_path)} != {expected}")
    table = torch.from_file(table_path, shared=True, size=n * int(raw_weight.shape[1]), dtype=torch.bfloat16).view(n, int(raw_weight.shape[1]))
    return CompactNgramEmbedding(raw_weight, ids, table)


def load_ple_to_ram(raw_path: str, vocab_size: int, dim: int, chunk_bytes: int = 1 << 28, log_fn: Any = None) -> torch.Tensor:
    """Read the merged BF16 PLE table fully into anonymous CPU RAM."""
    row_bytes = int(dim) * 2
    nbytes = int(vocab_size) * row_bytes
    size = os.path.getsize(raw_path)
    if size != nbytes:
        raise ValueError(f"PLE raw size {size} != expected {nbytes}")
    tensor = torch.empty((int(vocab_size), int(dim)), dtype=torch.bfloat16)
    dst = tensor.view(torch.uint8).numpy().reshape(-1)
    off = 0
    next_log = 0
    with open(raw_path, "rb") as f:
        while off < nbytes:
            buf = f.read(min(int(chunk_bytes), nbytes - off))
            if not buf:
                raise RuntimeError(f"incomplete PLE raw file at {off}/{nbytes}")
            arr = np.frombuffer(buf, dtype=np.uint8)
            dst[off:off + arr.size] = arr
            off += arr.size
            if log_fn is not None and off >= next_log:
                log_fn(f"PLE RAM load: {off / 1e9:.1f}/{nbytes / 1e9:.1f} GB")
                next_log = off + 5 * (1 << 30)
    if log_fn is not None:
        log_fn(f"PLE RAM ready: {nbytes / 1e9:.2f} GB")
    return tensor
