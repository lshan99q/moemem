"""Tests for the pure-Python safetensors reader/writer and memory format."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from moemem_trainer import weights
from moemem_trainer.weights import (
    MemoryFormatError,
    atomic_write_json,
    decode_safetensors,
    encode_safetensors,
    format_layers_csv,
    format_layers_range,
    load_memory_file,
    load_safetensors,
    memory_metadata,
    memory_tensor_specs,
    parse_layers,
    save_memory_file,
    save_safetensors,
    validate_memory_file,
    validate_with_safetensors,
)


def _tensors(layers=(2, 3), rank=4, hidden=8):
    rng = np.random.default_rng(0)
    out = {}
    for layer in layers:
        out[f"layers.{layer}.up"] = rng.normal(size=(rank, hidden)).astype(np.float16)
        out[f"layers.{layer}.down"] = rng.normal(size=(hidden, rank)).astype(np.float16)
        out[f"layers.{layer}.gate_w"] = rng.normal(size=(hidden,)).astype(np.float16)
        out[f"layers.{layer}.gate_b"] = np.asarray([-5.0], dtype=np.float32)
    return out


def test_parse_layers() -> None:
    assert parse_layers("20-35") == tuple(range(20, 36))
    assert parse_layers("2, 1,3") == (1, 2, 3)
    assert parse_layers([5, 4]) == (4, 5)
    assert parse_layers(7) == (7,)
    assert format_layers_range((20, 21, 22)) == "20-22"
    assert format_layers_range((1, 3)) == "1,3"
    assert format_layers_csv((3, 1)) == "1,3"
    with pytest.raises(MemoryFormatError):
        parse_layers("5-2")
    with pytest.raises(MemoryFormatError):
        parse_layers("1,1")
    with pytest.raises(MemoryFormatError):
        parse_layers("")
    with pytest.raises(MemoryFormatError):
        parse_layers("abc")


def test_safetensors_roundtrip_metadata_and_dtypes(tmp_path) -> None:
    tensors = _tensors()
    metadata = memory_metadata(
        version="v1",
        layers=(2, 3),
        rank=4,
        hidden=8,
        base_model="base",
        created="2026-01-01T00:00:00Z",
        epoch=7,
        metrics={"loss": 0.5},
    )
    path = tmp_path / "memory.safetensors"
    size = save_safetensors(path, tensors, metadata)
    assert size == path.stat().st_size

    loaded, meta = load_safetensors(path)
    assert meta == metadata
    assert meta["activation"] == "silu"
    assert set(loaded) == set(tensors)
    for name, arr in tensors.items():
        assert loaded[name].dtype == arr.dtype
        assert loaded[name].shape == arr.shape
        np.testing.assert_array_equal(loaded[name], arr)

    # Raw header must use the safetensors dtype names.
    raw = path.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    assert header["layers.2.up"]["dtype"] == "F16"
    assert header["layers.2.gate_b"]["dtype"] == "F32"
    assert header["__metadata__"]["format"] == "moemem-1"

    # The optional reference package should accept the file.
    assert validate_with_safetensors(path) is True

    mf = load_memory_file(path)
    assert mf.layers == (2, 3)
    assert mf.rank == 4
    assert mf.hidden == 8
    assert mf.version == "v1"
    assert mf.base_model == "base"
    assert mf.epoch == 7
    assert mf.activation == "silu"
    assert mf.metrics == {"loss": 0.5}
    assert set(mf.layer_arrays()[3]) == {"up", "down", "gate_w", "gate_b"}


def test_encode_decode_pure_python_roundtrip() -> None:
    tensors = {
        "a": np.arange(6, dtype=np.float32).reshape(2, 3),
        "b": np.arange(4, dtype=np.float16),
    }
    data = encode_safetensors(tensors, {"x": "y"})
    decoded, meta = decode_safetensors(data)
    assert meta == {"x": "y"}
    np.testing.assert_array_equal(decoded["a"], tensors["a"])
    np.testing.assert_array_equal(decoded["b"], tensors["b"])


def test_decode_rejects_bad_files() -> None:
    with pytest.raises(MemoryFormatError):
        decode_safetensors(b"short")
    data = encode_safetensors({"a": np.zeros(2, dtype=np.float32)})
    with pytest.raises(MemoryFormatError):
        decode_safetensors(data[:-4])  # trailing data check / size mismatch
    with pytest.raises(MemoryFormatError):
        encode_safetensors({"a": np.zeros(2, dtype=np.int32)})


def test_validate_memory_file_rejects_bad_shape_and_metadata() -> None:
    tensors = _tensors()
    meta = memory_metadata(
        version="v1",
        layers=(2, 3),
        rank=4,
        hidden=8,
        base_model="base",
        created="2026-01-01T00:00:00Z",
    )
    validate_memory_file(tensors, meta)
    broken = dict(tensors)
    broken["layers.2.up"] = broken["layers.2.up"].astype(np.float32)
    with pytest.raises(MemoryFormatError, match="must be F16"):
        validate_memory_file(broken, meta)
    missing = {k: v for k, v in tensors.items() if k != "layers.3.gate_b"}
    with pytest.raises(MemoryFormatError, match="missing tensor"):
        validate_memory_file(missing, meta)
    bad_meta = dict(meta)
    bad_meta.pop("format")
    with pytest.raises(MemoryFormatError, match="missing required keys"):
        validate_memory_file(tensors, bad_meta)
    bad_meta = dict(meta, format="other")
    with pytest.raises(MemoryFormatError, match="unsupported format"):
        validate_memory_file(tensors, bad_meta)
    assert set(memory_tensor_specs((2,), 4, 8)) == {
        "layers.2.up",
        "layers.2.down",
        "layers.2.gate_w",
        "layers.2.gate_b",
    }


def test_save_memory_file_and_atomic_json(tmp_path) -> None:
    path = tmp_path / "nested" / "memory.safetensors"
    tensors = _tensors()
    size = save_memory_file(
        path,
        tensors,
        version="v2",
        layers=(2, 3),
        rank=4,
        hidden=8,
        base_model="base",
        created="2026-01-01T00:00:00Z",
        epoch=3,
        metrics={"loss": 1.0},
    )
    assert size > 0
    mf = load_memory_file(path)
    assert mf.version == "v2"
    assert mf.epoch == 3
    # Atomic writes leave no temp files behind.
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]

    json_path = tmp_path / "result.json"
    atomic_write_json(json_path, {"ok": True, "中文": "值"})
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"ok": True, "中文": "值"}
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_weights_helpers_smoke() -> None:
    # Dtype table exposes exactly the contract dtypes.
    assert set(weights.DTYPE_TO_NAME.values()) == {"F16", "F32"}
