"""Tests for the PyTorch memory-expert module."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from moemem_trainer.model import MemoryExpert, MemoryExpertConfig
from moemem_trainer.weights import (
    MemoryFormatError,
    load_memory_file,
    memory_metadata,
    save_safetensors,
)


def test_config_parsing_and_defaults() -> None:
    cfg = MemoryExpertConfig.from_spec("20-35", 64, 2048, base_model="m", version="v2")
    assert cfg.layers == tuple(range(20, 36))
    assert cfg.num_layers == 16
    assert cfg.layers_range() == "20-35"
    assert cfg.layers_csv() == ",".join(str(x) for x in range(20, 36))
    assert cfg.rank == 64
    assert cfg.hidden == 2048
    assert cfg.base_model == "m"
    assert cfg.version == "v2"
    cfg2 = MemoryExpertConfig.from_metadata(
        {"layers": "1,3", "rank": "4", "hidden": "8", "base_model": "b", "version": "v1"}
    )
    assert cfg2.layers == (1, 3)
    assert cfg2.layers_range() == "1,3"
    with pytest.raises(MemoryFormatError):
        MemoryExpertConfig.from_spec("", 1, 1)


def test_init_and_gate_b() -> None:
    cfg = MemoryExpertConfig(layers=(0, 1, 2), rank=4, hidden=8)
    model = MemoryExpert(cfg)
    # up is small-normal (std = 1/sqrt(hidden)); down and gate_w are zero.
    assert torch.count_nonzero(model.up) > 0
    assert torch.count_nonzero(model.down) == 0
    assert torch.count_nonzero(model.gate_w) == 0
    assert float(model.up.detach().std()) == pytest.approx(
        1.0 / math.sqrt(8), rel=0.35
    )
    assert torch.allclose(model.gate_b, torch.full((3,), -2.0))
    assert model.up.shape == (3, 4, 8)
    assert model.down.shape == (3, 8, 4)
    assert model.gate_w.shape == (3, 8)
    assert model.gate_b.shape == (3,)
    # Zero down implies zero delta and gate = sigmoid(-2).
    x = torch.randn(2, 3, 8)
    delta, gate = model.forward_all(x)
    assert torch.count_nonzero(delta) == 0
    assert torch.allclose(gate, torch.full((2, 3), torch.sigmoid(torch.tensor(-2.0))))


def test_forward_formula_matches_manual_computation() -> None:
    torch.manual_seed(7)
    cfg = MemoryExpertConfig(layers=(1, 5, 9), rank=4, hidden=8)
    model = MemoryExpert(cfg)
    with torch.no_grad():
        model.up.normal_()
        model.down.normal_()
        model.gate_w.normal_()
        model.gate_b.copy_(torch.tensor([-1.0, 0.5, 2.0]))

    x = torch.randn(3, 3, 8)
    delta, gate = model.forward_all(x)
    expected_gate = torch.empty(3, 3)
    expected_delta = torch.empty(3, 3, 8)
    for pos in range(3):
        xp = x[:, pos, :]
        logits = (xp @ model.gate_w[pos]) / math.sqrt(8) + model.gate_b[pos]
        g = torch.sigmoid(logits)
        h = torch.nn.functional.silu(xp @ model.up[pos].T)
        raw = h @ model.down[pos].T
        expected_gate[:, pos] = g
        expected_delta[:, pos, :] = g.unsqueeze(-1) * raw
    assert torch.allclose(gate, expected_gate, atol=1e-6)
    assert torch.allclose(delta, expected_delta, atol=1e-6)
    assert torch.allclose(model.apply_all(x), x + expected_delta, atol=1e-6)

    # Single-layer API must agree with the vectorised computation.
    layer = 5
    pos = 1
    assert torch.allclose(model.gate(x[:, pos, :], layer), expected_gate[:, pos], atol=1e-6)
    assert torch.allclose(
        model.delta(x[:, pos, :], layer), expected_delta[:, pos, :], atol=1e-6
    )
    assert torch.allclose(
        model.forward(x[:, pos, :], layer), expected_delta[:, pos, :], atol=1e-6
    )
    with pytest.raises(KeyError):
        model.delta(x[:, 0, :], 2)


def test_forward_uses_silu_activation() -> None:
    cfg = MemoryExpertConfig(layers=(0,), rank=2, hidden=3)
    model = MemoryExpert(cfg)
    with torch.no_grad():
        model.up.copy_(
            torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        )
        model.down.copy_(
            torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]])
        )
        model.gate_w.zero_()
        model.gate_b.fill_(30.0)

    x = torch.tensor([[[-1.0, 0.0, 0.0]]])
    delta, gate = model.forward_all(x)
    h = torch.nn.functional.silu(torch.tensor([[-1.0, 0.0]]))
    expected_raw = h @ model.down[0].T
    assert torch.allclose(gate, torch.ones_like(gate), atol=1e-4)
    assert torch.allclose(delta, expected_raw.unsqueeze(0), atol=1e-6)
    # SiLU keeps a non-zero negative branch (ReLU would give 0).
    assert float(expected_raw.detach()[0, 0]) < 0.0
    assert torch.allclose(
        model.raw_delta(x[:, 0, :], 0),
        expected_raw.unsqueeze(0),
        atol=1e-6,
    )


def test_save_load_preserves_weights_and_metadata(tmp_path) -> None:
    torch.manual_seed(11)
    cfg = MemoryExpertConfig.from_spec("1-3", 4, 8, base_model="base-x", version="v1")
    model = MemoryExpert(cfg)
    with torch.no_grad():
        model.up.normal_(0, 0.1)
        model.down.normal_(0, 0.1)
        model.gate_w.normal_(0, 0.1)
        model.gate_b.fill_(-2.0)
    path = tmp_path / "memory.safetensors"
    size = model.save_safetensors(
        path,
        version="v3",
        created="2026-01-01T00:00:00Z",
        epoch=9,
        metrics={"loss": 0.25, "memory_gate_mean": 0.5, "generic_gate_mean": 0.1},
    )
    assert size == path.stat().st_size
    mf = load_memory_file(path)
    assert mf.metadata["format"] == "moemem-1"
    assert mf.metadata["activation"] == "silu"
    assert mf.activation == "silu"
    assert mf.version == "v3"
    assert mf.layers == (1, 2, 3)
    assert mf.metadata["layers"] == "1,2,3"
    assert mf.rank == 4
    assert mf.hidden == 8
    assert mf.base_model == "base-x"
    assert mf.created == "2026-01-01T00:00:00Z"
    assert mf.epoch == 9
    assert mf.metrics["loss"] == 0.25
    assert mf.tensors["layers.1.up"].dtype == np.float16
    assert mf.tensors["layers.1.gate_b"].dtype == np.float32

    loaded, _ = MemoryExpert.from_safetensors(path)
    assert loaded.config.layers == (1, 2, 3)
    # F16 storage rounds the weights; tolerance reflects half precision.
    assert torch.allclose(loaded.up, model.up, atol=2e-3)
    assert torch.allclose(loaded.down, model.down, atol=2e-3)
    assert torch.allclose(loaded.gate_w, model.gate_w, atol=2e-3)
    assert torch.allclose(loaded.gate_b, model.gate_b, atol=1e-6)

    # Geometry mismatch is rejected in strict mode.
    other = MemoryExpert(MemoryExpertConfig(layers=(1, 2, 3, 4), rank=4, hidden=8))
    with pytest.raises(MemoryFormatError):
        other.load_safetensors(path)


def test_load_v1_file_without_activation_metadata(tmp_path) -> None:
    cfg = MemoryExpertConfig(layers=(1,), rank=2, hidden=4)
    model = MemoryExpert(cfg)
    meta = memory_metadata(
        version="v1",
        layers=(1,),
        rank=2,
        hidden=4,
        base_model="legacy",
        created="2025-01-01T00:00:00Z",
    )
    meta.pop("activation")
    path = tmp_path / "legacy.safetensors"
    save_safetensors(path, model.state_tensors(), meta)
    mf = load_memory_file(path)
    assert mf.version == "v1"
    assert mf.activation == "silu"
    loaded, _ = MemoryExpert.from_safetensors(path)
    assert torch.allclose(loaded.up, model.up, atol=2e-3)
