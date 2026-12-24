"""Minimal pure-Python safetensors reader/writer for MoEMem memory weights.

The on-disk layout follows the safetensors specification:

* 8 bytes little-endian ``uint64`` header length ``N``;
* ``N`` bytes UTF-8 JSON header mapping tensor names to
  ``{"dtype", "shape", "data_offsets"}`` plus an optional ``"__metadata__"``
  string-to-string map;
* the concatenated raw little-endian tensor data.

Only the dtypes required by CONTRACT.md section 1 are supported: ``F16`` and
``F32``.  The optional ``safetensors`` package is *not* required; when it is
installed, :func:`validate_with_safetensors` can be used to cross-check files
written by this module.
"""

from __future__ import annotations

import json
import os
import re
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

MEMORY_FORMAT = "moemem-1"
DTYPE_TO_NAME: dict[np.dtype, str] = {
    np.dtype(np.float16): "F16",
    np.dtype(np.float32): "F32",
}
NAME_TO_DTYPE: dict[str, np.dtype] = {
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
}
DTYPE_SIZE: dict[str, int] = {"F16": 2, "F32": 4}

REQUIRED_METADATA = (
    "format",
    "version",
    "layers",
    "rank",
    "hidden",
    "base_model",
    "created",
)


class MemoryFormatError(ValueError):
    """Raised when a safetensors file or metadata violates the memory format."""


# ---------------------------------------------------------------------------
# Layers specification helpers
# ---------------------------------------------------------------------------

_RANGE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")


def parse_layers(spec: str | Sequence[int] | int) -> tuple[int, ...]:
    """Parse a layer specification into a sorted tuple of layer numbers.

    Accepts ``"20-35"`` (inclusive range), ``"20,21,22"``, a JSON-ish list of
    ints, or an actual sequence of ints.  Duplicates are rejected so that the
    mapping between file tensors and layer indices stays unambiguous.
    """

    if isinstance(spec, (tuple, list)):
        layers = [int(x) for x in spec]
    elif isinstance(spec, int):
        layers = [spec]
    elif isinstance(spec, str):
        text = spec.strip()
        if not text:
            raise MemoryFormatError("layers specification is empty")
        m = _RANGE_RE.match(text)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            if start > end:
                raise MemoryFormatError(f"invalid layer range: {spec!r}")
            layers = list(range(start, end + 1))
        else:
            parts = [p for p in re.split(r"[\s,]+", text) if p]
            try:
                layers = [int(p) for p in parts]
            except ValueError as exc:
                raise MemoryFormatError(
                    f"invalid layers specification: {spec!r}"
                ) from exc
    else:
        raise MemoryFormatError(f"unsupported layers specification: {spec!r}")

    if not layers:
        raise MemoryFormatError("layers specification is empty")
    if any(layer < 0 for layer in layers):
        raise MemoryFormatError(f"negative layer index in {spec!r}")
    if len(set(layers)) != len(layers):
        raise MemoryFormatError(f"duplicate layer index in {spec!r}")
    return tuple(sorted(layers))


def format_layers_range(layers: Sequence[int]) -> str:
    """Format layers as ``"20-35"`` when contiguous, otherwise comma separated."""

    values = sorted(int(x) for x in layers)
    if values and values == list(range(values[0], values[-1] + 1)):
        return f"{values[0]}-{values[-1]}"
    return ",".join(str(x) for x in values)


def format_layers_csv(layers: Sequence[int]) -> str:
    """Format layers as the comma separated list used in file metadata."""

    return ",".join(str(int(x)) for x in sorted(layers))


# ---------------------------------------------------------------------------
# Atomic file helpers
# ---------------------------------------------------------------------------


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Write ``data`` to ``path`` atomically (tmp file + fsync + rename)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        try:
            dir_fd = os.open(str(target.parent), os.O_RDONLY)
        except OSError:  # pragma: no cover - best effort directory fsync
            dir_fd = -1
        if dir_fd >= 0:
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(path: str | os.PathLike[str], obj: Any, *, indent: int | None = 2) -> None:
    """Atomically write ``obj`` as UTF-8 JSON."""

    text = json.dumps(obj, ensure_ascii=False, indent=indent, sort_keys=False)
    atomic_write_bytes(path, text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Safetensors primitives
# ---------------------------------------------------------------------------


def _prod(shape: Iterable[int]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


def _validate_metadata(metadata: Any) -> dict[str, str]:
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise MemoryFormatError("safetensors metadata must be a JSON object")
    out: dict[str, str] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise MemoryFormatError(
                f"safetensors metadata must map strings to strings (got {key!r}: {value!r})"
            )
        out[key] = value
    return out


def encode_safetensors(
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Serialize ``tensors`` and ``metadata`` into safetensors bytes."""

    meta = _validate_metadata(dict(metadata or {}))
    header: dict[str, Any] = {}
    if meta:
        header["__metadata__"] = meta
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        if not isinstance(name, str) or not name:
            raise MemoryFormatError(f"invalid tensor name: {name!r}")
        if name == "__metadata__":
            raise MemoryFormatError("tensor name '__metadata__' is reserved")
        arr = np.asarray(tensors[name])
        dtype_name = DTYPE_TO_NAME.get(arr.dtype)
        if dtype_name is None:
            raise MemoryFormatError(
                f"tensor {name!r} has unsupported dtype {arr.dtype} "
                "(only float16/F16 and float32/F32 are allowed)"
            )
        arr = np.ascontiguousarray(arr.astype(NAME_TO_DTYPE[dtype_name], copy=False))
        raw = arr.tobytes(order="C")
        header[name] = {
            "dtype": dtype_name,
            "shape": [int(x) for x in arr.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(
        header, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    # Pad the header so the data section starts 8-byte aligned (like the
    # reference implementation).  Spaces are valid JSON whitespace.
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)



def decode_safetensors(data: bytes, *, strict: bool = True) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Parse safetensors bytes into ``(tensors, metadata)``."""

    if len(data) < 8:
        raise MemoryFormatError("file is too small to be a safetensors file")
    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len == 0 or header_len > len(data) - 8:
        raise MemoryFormatError(f"invalid safetensors header length: {header_len}")
    header_end = 8 + header_len
    try:
        header = json.loads(data[8:header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MemoryFormatError(f"invalid safetensors header JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise MemoryFormatError("safetensors header must be a JSON object")
    metadata = _validate_metadata(header.pop("__metadata__", {}))
    body = memoryview(data)[header_end:]
    tensors: dict[str, np.ndarray] = {}
    intervals: list[tuple[int, int, str]] = []
    for name, info in header.items():
        if not isinstance(name, str) or not isinstance(info, dict):
            raise MemoryFormatError(f"invalid tensor entry for {name!r}")
        try:
            dtype_name = info["dtype"]
            shape = info["shape"]
            offsets = info["data_offsets"]
        except KeyError as exc:
            raise MemoryFormatError(f"tensor {name!r} is missing field {exc}") from exc
        if dtype_name not in NAME_TO_DTYPE:
            raise MemoryFormatError(
                f"tensor {name!r} has unsupported dtype {dtype_name!r}"
            )
        if not isinstance(shape, list) or any(
            not isinstance(d, int) or d < 0 for d in shape
        ):
            raise MemoryFormatError(f"tensor {name!r} has invalid shape {shape!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) for o in offsets)
        ):
            raise MemoryFormatError(f"tensor {name!r} has invalid data_offsets {offsets!r}")
        begin, end = offsets
        if begin < 0 or end < begin or end > len(body):
            raise MemoryFormatError(
                f"tensor {name!r} data_offsets [{begin}, {end}] out of range (data={len(body)})"
            )
        expected = _prod(shape) * DTYPE_SIZE[dtype_name]
        if end - begin != expected:
            raise MemoryFormatError(
                f"tensor {name!r} byte size {end - begin} does not match "
                f"shape {shape} x {dtype_name} ({expected})"
            )
        arr = np.frombuffer(body[begin:end], dtype=NAME_TO_DTYPE[dtype_name])
        arr = arr.reshape(shape).astype(NAME_TO_DTYPE[dtype_name], copy=True)
        tensors[name] = arr
        intervals.append((begin, end, name))
    if strict:
        intervals.sort()
        prev_end = 0
        for begin, end, name in intervals:
            if begin != prev_end:
                raise MemoryFormatError(
                    f"tensor {name!r} data is not contiguous with the previous tensor "
                    f"(expected offset {prev_end}, got {begin})"
                )
            prev_end = end
        if prev_end != len(body):
            raise MemoryFormatError(
                f"safetensors data section has {len(body) - prev_end} trailing bytes"
            )
    return tensors, metadata


def save_safetensors(
    path: str | os.PathLike[str],
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Atomically write ``tensors``/``metadata`` to ``path``; return byte size."""

    data = encode_safetensors(tensors, metadata)
    atomic_write_bytes(path, data)
    return len(data)


def load_safetensors(
    path: str | os.PathLike[str], *, strict: bool = True
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read a safetensors file into ``(tensors, metadata)``."""

    data = Path(path).read_bytes()
    return decode_safetensors(data, strict=strict)


def validate_with_safetensors(path: str | os.PathLike[str]) -> bool:
    """Cross-check a file with the optional ``safetensors`` package.

    Returns ``True`` when the package is not installed (nothing to validate),
    otherwise raises if the package rejects the file.  Used by tests and as a
    defensive validator.
    """

    try:
        from safetensors import safe_open  # type: ignore
    except ImportError:
        return True
    with safe_open(str(path), framework="numpy") as fh:  # pragma: no cover - optional
        list(fh.keys())
        fh.metadata()
    return True


# ---------------------------------------------------------------------------
# Memory-weight specific validation
# ---------------------------------------------------------------------------


@dataclass
class MemoryFile:
    """Parsed MoEMem memory weights file."""

    metadata: dict[str, str]
    tensors: dict[str, np.ndarray]
    layers: tuple[int, ...]
    rank: int
    hidden: int
    version: str
    base_model: str
    created: str
    activation: str = "silu"
    epoch: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def layer_arrays(self) -> dict[int, dict[str, np.ndarray]]:
        """Return tensors grouped by layer number."""

        out: dict[int, dict[str, np.ndarray]] = {}
        for layer in self.layers:
            out[layer] = {
                "up": self.tensors[f"layers.{layer}.up"],
                "down": self.tensors[f"layers.{layer}.down"],
                "gate_w": self.tensors[f"layers.{layer}.gate_w"],
                "gate_b": self.tensors[f"layers.{layer}.gate_b"],
            }
        return out


def memory_tensor_specs(
    layers: Sequence[int], rank: int, hidden: int
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Expected tensor names mapped to ``(dtype, shape)`` for a memory file."""

    specs: dict[str, tuple[str, tuple[int, ...]]] = {}
    for layer in layers:
        specs[f"layers.{layer}.up"] = ("F16", (rank, hidden))
        specs[f"layers.{layer}.down"] = ("F16", (hidden, rank))
        specs[f"layers.{layer}.gate_w"] = ("F16", (hidden,))
        specs[f"layers.{layer}.gate_b"] = ("F32", (1,))
    return specs


def validate_memory_file(
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str],
    *,
    require_exact_tensors: bool = True,
) -> MemoryFile:
    """Validate memory-format metadata and tensor shapes/dtypes."""

    meta = _validate_metadata(dict(metadata))
    missing = [key for key in REQUIRED_METADATA if key not in meta]
    if missing:
        raise MemoryFormatError(f"metadata is missing required keys: {', '.join(missing)}")
    if meta["format"] != MEMORY_FORMAT:
        raise MemoryFormatError(
            f"unsupported format {meta['format']!r} (expected {MEMORY_FORMAT!r})"
        )
    layers = parse_layers(meta["layers"])
    try:
        rank = int(meta["rank"])
        hidden = int(meta["hidden"])
    except ValueError as exc:
        raise MemoryFormatError("metadata rank/hidden must be integers") from exc
    if rank <= 0 or hidden <= 0:
        raise MemoryFormatError(f"invalid rank/hidden in metadata: rank={rank} hidden={hidden}")

    specs = memory_tensor_specs(layers, rank, hidden)
    if require_exact_tensors:
        extra = sorted(set(tensors) - set(specs))
        if extra:
            raise MemoryFormatError(f"unexpected tensors in memory file: {', '.join(extra[:8])}")
    for name, (dtype_name, shape) in specs.items():
        if name not in tensors:
            raise MemoryFormatError(f"missing tensor {name!r}")
        arr = tensors[name]
        actual_dtype = DTYPE_TO_NAME.get(arr.dtype)
        if actual_dtype != dtype_name:
            raise MemoryFormatError(
                f"tensor {name!r} must be {dtype_name}, got {actual_dtype or arr.dtype}"
            )
        if tuple(arr.shape) != shape:
            raise MemoryFormatError(
                f"tensor {name!r} must have shape {shape}, got {tuple(arr.shape)}"
            )

    epoch: int | None = None
    if meta.get("epoch") not in (None, ""):
        try:
            epoch = int(meta["epoch"])
        except ValueError as exc:
            raise MemoryFormatError(f"invalid epoch metadata: {meta['epoch']!r}") from exc
    metrics: dict[str, Any] = {}
    if meta.get("metrics"):
        try:
            parsed = json.loads(meta["metrics"])
        except json.JSONDecodeError as exc:
            raise MemoryFormatError(f"invalid metrics metadata JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise MemoryFormatError("metrics metadata must be a JSON object")
        metrics = parsed

    return MemoryFile(
        metadata=meta,
        tensors=dict(tensors),
        layers=layers,
        rank=rank,
        hidden=hidden,
        version=meta["version"],
        base_model=meta["base_model"],
        created=meta["created"],
        # v1 files predate the activation metadata; the v2 model treats them
        # as SiLU weights so old checkpoints remain loadable.
        activation=str(meta.get("activation") or "silu"),
        epoch=epoch,
        metrics=metrics,
    )


def load_memory_file(
    path: str | os.PathLike[str], *, strict: bool = True, require_exact_tensors: bool = True
) -> MemoryFile:
    """Load and validate a MoEMem memory weights file."""

    tensors, metadata = load_safetensors(path, strict=strict)
    return validate_memory_file(tensors, metadata, require_exact_tensors=require_exact_tensors)


def memory_metadata(
    *,
    version: str,
    layers: Sequence[int],
    rank: int,
    hidden: int,
    base_model: str,
    created: str,
    epoch: int | None = None,
    metrics: Mapping[str, Any] | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the canonical metadata dict for a memory file."""

    meta: dict[str, str] = {
        "format": MEMORY_FORMAT,
        "version": str(version),
        "layers": format_layers_csv(layers),
        "rank": str(int(rank)),
        "hidden": str(int(hidden)),
        "base_model": str(base_model),
        "created": str(created),
        "activation": "silu",
    }
    if epoch is not None:
        meta["epoch"] = str(int(epoch))
    if metrics is not None:
        meta["metrics"] = json.dumps(dict(metrics), ensure_ascii=False, sort_keys=True)
    if extra:
        for key, value in extra.items():
            meta[str(key)] = str(value)
    return meta


def save_memory_file(
    path: str | os.PathLike[str],
    tensors: Mapping[str, np.ndarray],
    *,
    version: str,
    layers: Sequence[int],
    rank: int,
    hidden: int,
    base_model: str,
    created: str,
    epoch: int | None = None,
    metrics: Mapping[str, Any] | None = None,
    extra: Mapping[str, str] | None = None,
) -> int:
    """Validate and atomically save a MoEMem memory weights file."""

    meta = memory_metadata(
        version=version,
        layers=layers,
        rank=rank,
        hidden=hidden,
        base_model=base_model,
        created=created,
        epoch=epoch,
        metrics=metrics,
        extra=extra,
    )
    validate_memory_file(tensors, meta)
    return save_safetensors(path, tensors, meta)
