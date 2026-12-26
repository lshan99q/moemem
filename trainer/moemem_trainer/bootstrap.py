"""Bootstrap Prior (memory_v0_bootstrap.safetensors) helpers (V4 spec §4.5).

Provides:
- Loading & validating ``trainer/data/bootstrap_prior.jsonl`` covering the 3
  foundational instincts: honest_brake, natural_attribution, generic_anchor.
- Mixing 5%~10% bootstrap prior replay into everyday incremental training.
- Building/validating ``memory_v0_bootstrap.safetensors`` metadata.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import weights

REQUIRED_INSTINCTS = ("honest_brake", "natural_attribution", "generic_anchor")
FORBIDDEN_ATTRIBUTION_TERMS = (
    "工具注入",
    "系统提示",
    "上下文",
    "权重",
    "system prompt",
    "tool injection",
    "context window",
    "memory weight",
)
DEFAULT_BOOTSTRAP_REPLAY_RATIO = 0.08
DEFAULT_PRIOR_PATH = Path(__file__).resolve().parent.parent / "data" / "bootstrap_prior.jsonl"


def resolve_bootstrap_prior_path(path: str | Path | None = None) -> Path:
    if path is not None and str(path).strip():
        candidate = Path(str(path)).expanduser()
        if candidate.exists():
            return candidate
    return DEFAULT_PRIOR_PATH


def validate_bootstrap_rows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Validate bootstrap_prior.jsonl entries against V4 §4.5 invariants."""

    errors: list[str] = []
    if not rows:
        return ["bootstrap prior dataset is empty"]
    seen_instincts: set[str] = set()
    for idx, row in enumerate(rows):
        query = str(row.get("query") or "").strip()
        answer = str(row.get("answer") or "").strip()
        instinct = str(row.get("instinct") or "").strip()
        if not query or not answer:
            errors.append(f"row {idx}: query and answer must be non-empty")
            continue
        if instinct:
            seen_instincts.add(instinct)
        if instinct == "natural_attribution":
            low = answer.lower()
            for term in FORBIDDEN_ATTRIBUTION_TERMS:
                if term.lower() in low:
                    errors.append(f"row {idx} ({row.get('id')}): natural_attribution contains forbidden term {term!r}")
    for req in REQUIRED_INSTINCTS:
        if req not in seen_instincts:
            errors.append(f"missing required instinct category: {req}")
    return errors


def load_bootstrap_prior(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and validate bootstrap prior JSONL rows."""

    target = resolve_bootstrap_prior_path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        obj = json.loads(text)
        if not isinstance(obj, dict):
            continue
        query = str(obj.get("query") or "").strip()
        answer = str(obj.get("answer") or "").strip()
        if not query or not answer:
            continue
        kind = str(obj.get("kind") or ("generic" if obj.get("instinct") == "generic_anchor" else "memory"))
        rows.append({
            "id": str(obj.get("id") or f"bp-{len(rows) + 1}"),
            "memory_id": str(obj.get("id") or f"bp-{len(rows) + 1}"),
            "kind": kind,
            "instinct": str(obj.get("instinct") or "honest_brake"),
            "query": query,
            "answer": answer,
            "teacher_prompt": "",
            "sample_weight": float(obj.get("sample_weight", 1.0)),
            "bootstrap_replay": True,
        })
    return rows


def mix_bootstrap_replay(
    train_rows: Sequence[Mapping[str, Any]],
    prior_rows: Sequence[Mapping[str, Any]],
    *,
    ratio: float = DEFAULT_BOOTSTRAP_REPLAY_RATIO,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mix a lightweight 5%~10% bootstrap prior replay into daily training rows."""

    base = [dict(r) for r in train_rows]
    if not prior_rows or ratio <= 0.0:
        return base
    clamped = min(0.5, max(0.0, float(ratio)))
    if not base:
        return [dict(r) for r in prior_rows]
    target_count = max(1, int(math.ceil(len(base) * clamped)))
    rng = random.Random(seed)
    pool = [dict(r) for r in prior_rows]
    # Prioritize balanced instinct coverage (honest_brake + natural_attribution first).
    by_instinct: dict[str, list[dict[str, Any]]] = {}
    for item in pool:
        by_instinct.setdefault(str(item.get("instinct") or "other"), []).append(item)
    for items in by_instinct.values():
        rng.shuffle(items)
    picked: list[dict[str, Any]] = []
    order = list(REQUIRED_INSTINCTS) + [k for k in by_instinct if k not in REQUIRED_INSTINCTS]
    while len(picked) < target_count:
        progressed = False
        for key in order:
            bucket = by_instinct.get(key)
            if bucket:
                picked.append(bucket.pop())
                progressed = True
                if len(picked) >= target_count:
                    break
        if not progressed:
            # Cycle deterministically if target_count > len(pool).
            picked.append(dict(rng.choice(pool)))
    return base + picked


def create_zero_bootstrap_safetensors(
    output_path: str | Path,
    *,
    layers: str | Sequence[int] = "20-35",
    rank: int = 256,
    hidden: int = 2048,
    base_model: str = "qwen4-35b-a3b",
    version: str = "v0",
) -> Path:
    """Create a valid fallback all-zero v0 safetensors matching target geometry."""

    layer_ids = weights.parse_layers(layers)
    tensors: dict[str, np.ndarray] = {}
    for layer in layer_ids:
        tensors[f"layers.{layer}.up"] = np.zeros((rank, hidden), dtype=np.float16)
        tensors[f"layers.{layer}.down"] = np.zeros((hidden, rank), dtype=np.float16)
        tensors[f"layers.{layer}.gate_w"] = np.zeros((hidden,), dtype=np.float16)
        tensors[f"layers.{layer}.gate_b"] = np.zeros((1,), dtype=np.float32)
    meta = {
        "format": weights.MEMORY_FORMAT,
        "version": str(version),
        "layers": weights.format_layers_range(layer_ids),
        "rank": str(int(rank)),
        "hidden": str(int(hidden)),
        "base_model": str(base_model),
        "created": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "bootstrap": "fallback_zero",
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    weights.save_safetensors(out, tensors, meta)
    return out
