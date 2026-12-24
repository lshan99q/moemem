"""Training loop tests: loss formula, convergence, checkpoints, cancellation."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from moemem_trainer.cancel import Cancellation
from moemem_trainer.errors import TrainingCancelled
from moemem_trainer.model import MemoryExpertConfig
from moemem_trainer.train import (
    Dataset,
    MemoryTrainer,
    TrainSettings,
    phase1_epoch_count,
    quality_gate_met,
    resolve_device,
    state_path_for,
)
from moemem_trainer.weights import load_memory_file

LAYERS = (0, 1, 2, 3)
RANK = 8
HIDDEN = 64


def make_dataset(
    *,
    n_mem: int = 24,
    n_gen: int = 6,
    layers: tuple[int, ...] = LAYERS,
    rank: int = RANK,
    hidden: int = HIDDEN,
    seed: int = 0,
) -> Dataset:
    rng = np.random.default_rng(seed)
    num_layers = len(layers)
    base_mem = rng.normal(0.0, 1.0, size=(n_mem, num_layers, hidden)).astype(np.float32)
    a = rng.normal(0.0, 0.25, size=(num_layers, rank, hidden)).astype(np.float32)
    b = rng.normal(0.0, 0.25, size=(num_layers, hidden, rank)).astype(np.float32)
    h = np.einsum("nld,lrd->nlr", base_mem, a)
    delta = np.einsum("nlr,ldr->nld", h, b)
    teacher_mem = base_mem + delta
    base_gen = rng.normal(-1.0, 1.0, size=(n_gen, num_layers, hidden)).astype(np.float32)
    teacher_gen = base_gen.copy()
    base = np.concatenate([base_mem, base_gen], axis=0)
    teacher = np.concatenate([teacher_mem, teacher_gen], axis=0)
    kinds = np.asarray(["memory"] * n_mem + ["generic"] * n_gen, dtype=str)
    memory_ids = np.asarray([f"m{i % 3}" for i in range(n_mem)] + [""] * n_gen, dtype=str)
    return Dataset(
        base=base,
        teacher=teacher,
        kinds=kinds,
        memory_ids=memory_ids,
        layers=layers,
        hidden=hidden,
    )


def make_config(layers: tuple[int, ...] = LAYERS) -> MemoryExpertConfig:
    return MemoryExpertConfig(
        layers=layers, rank=RANK, hidden=HIDDEN, base_model="synthetic", version="v1"
    )


def test_dataset_roundtrip_and_validation(tmp_path) -> None:
    ds = make_dataset(n_mem=4, n_gen=2)
    path = tmp_path / "dataset.npz"
    ds.save(path)
    loaded = Dataset.load(path)
    np.testing.assert_array_equal(loaded.base, ds.base)
    np.testing.assert_array_equal(loaded.teacher, ds.teacher)
    assert loaded.kinds.tolist() == ds.kinds.tolist()
    assert loaded.memory_ids.tolist() == ds.memory_ids.tolist()
    assert loaded.layers == LAYERS
    assert loaded.hidden == HIDDEN
    assert loaded.memory_count == 4
    assert loaded.generic_count == 2
    assert loaded.queries is None

    with pytest.raises(Exception):
        Dataset(
            base=ds.base,
            teacher=ds.teacher[:, :2],
            kinds=ds.kinds,
            memory_ids=ds.memory_ids,
            layers=LAYERS,
            hidden=HIDDEN,
        )


def test_loss_formula_exact() -> None:
    ds = make_dataset(n_mem=3, n_gen=2, layers=(0, 1), rank=2, hidden=8, seed=5)
    config = MemoryExpertConfig(layers=(0, 1), rank=2, hidden=8)
    settings = TrainSettings(epochs=1, learning_rate=0.01, generic_ratio=0.2)
    trainer = MemoryTrainer(config, ds, settings, device="cpu")
    torch.manual_seed(3)
    with torch.no_grad():
        trainer.model.up.normal_(0, 0.1)
        trainer.model.down.normal_(0, 0.1)
        trainer.model.gate_w.normal_(0, 0.1)
        trainer.model.gate_b.copy_(torch.tensor([-2.0, -1.0]))

    base = torch.from_numpy(ds.base)
    teacher = torch.from_numpy(ds.teacher)
    is_mem = torch.from_numpy(ds.kinds == "memory")
    is_gen = torch.from_numpy(ds.kinds == "generic")
    total, stats = trainer._loss_terms(base, teacher, is_mem, is_gen)

    delta = trainer.model.raw_delta_all(base)
    gate = trainer.model.gate_all(base)
    mem_pred = delta[is_mem]
    mem_diff = teacher[is_mem] - base[is_mem]
    mem_sq_err = torch.mean((mem_pred - mem_diff) ** 2, dim=(-1, -2))
    mem_mse = mem_sq_err.mean()
    mem_denom = torch.mean(mem_diff**2) + 1e-6
    cosine = torch.nn.functional.cosine_similarity(
        mem_pred, mem_diff, dim=-1, eps=1e-8
    )
    pred_norm = torch.linalg.vector_norm(mem_pred, dim=-1)
    diff_norm = torch.linalg.vector_norm(mem_diff, dim=-1)
    cos_weight = torch.clamp(pred_norm / (diff_norm + 1e-6), max=1.0)
    cosine_loss = ((1.0 - cosine) * cos_weight).mean()
    mem_bce = torch.nn.functional.binary_cross_entropy(
        gate[is_mem], torch.full_like(gate[is_mem], 0.85)
    )
    expected_mem = (
        mem_mse / mem_denom
        + 0.3 * cosine_loss
        + 0.25 * mem_bce
    )
    gen_mse = torch.mean(delta[is_gen] ** 2)
    gen_bce = torch.nn.functional.binary_cross_entropy(
        gate[is_gen], torch.zeros_like(gate[is_gen])
    )
    low_layer_count = max(1, len((0, 1)) // 3)
    damping = 0.02 * torch.mean(delta[:, :low_layer_count, :] ** 2)
    expected = expected_mem + 0.2 * gen_mse + 0.6 * gen_bce + damping
    assert torch.allclose(total, expected, atol=1e-6)
    assert stats["loss"] == pytest.approx(float(expected.item()), abs=1e-6)
    assert stats["memory_mse"] == pytest.approx(float(mem_mse.item()), abs=1e-6)
    assert stats["generic_mse"] == pytest.approx(float(gen_mse.item()), abs=1e-6)
    assert stats["cosine_sim"] == pytest.approx(float(cosine.mean().item()), abs=1e-6)
    assert stats["damping"] == pytest.approx(float(damping.item()), abs=1e-6)
    assert stats["memory_gate_mean"] == pytest.approx(
        float(gate[is_mem].mean().item()), abs=1e-6
    )
    assert stats["generic_gate_mean"] == pytest.approx(
        float(gate[is_gen].mean().item()), abs=1e-6
    )


def test_phase1_loss_formula_exact() -> None:
    ds = make_dataset(n_mem=3, n_gen=2, layers=(0, 1), rank=2, hidden=8, seed=5)
    config = MemoryExpertConfig(layers=(0, 1), rank=2, hidden=8)
    trainer = MemoryTrainer(
        config, ds, TrainSettings(epochs=10, learning_rate=0.01), device="cpu"
    )
    torch.manual_seed(3)
    with torch.no_grad():
        trainer.model.up.normal_(0, 0.1)
        trainer.model.down.normal_(0, 0.1)
        trainer.model.gate_w.normal_(0, 0.1)
        trainer.model.gate_b.copy_(torch.tensor([-2.0, -1.0]))

    base = torch.from_numpy(ds.base)
    teacher = torch.from_numpy(ds.teacher)
    is_mem = torch.from_numpy(ds.kinds == "memory")
    is_gen = torch.from_numpy(ds.kinds == "generic")
    total, stats = trainer._loss_terms(
        base, teacher, is_mem, is_gen, phase=1
    )

    _, gate = trainer.model.forward_all(base)
    mem_bce = torch.nn.functional.binary_cross_entropy(
        gate[is_mem], torch.full_like(gate[is_mem], 0.85)
    )
    gen_bce = torch.nn.functional.binary_cross_entropy(
        gate[is_gen], torch.zeros_like(gate[is_gen])
    )
    expected = 0.4 * mem_bce + 0.8 * gen_bce
    assert torch.allclose(total, expected, atol=1e-6)
    assert stats["phase"] == 1.0
    assert stats["memory_loss"] == pytest.approx(float((0.4 * mem_bce).item()), abs=1e-6)
    assert stats["generic_loss"] == pytest.approx(float((0.8 * gen_bce).item()), abs=1e-6)
    assert stats["damping"] == 0.0


def test_phase1_epoch_count_and_quality_gate() -> None:
    assert phase1_epoch_count(80) == 12
    assert phase1_epoch_count(60) == 9
    assert phase1_epoch_count(20) == 8
    assert phase1_epoch_count(4) == 2
    assert phase1_epoch_count(0) == 0
    assert phase1_epoch_count(1) == 0
    assert quality_gate_met(
        {
            "memory_gate_mean": 0.7,
            "generic_gate_mean": 0.02,
            "gate_separation": 0.68,
        }
    )
    assert not quality_gate_met(
        {
            "memory_gate_mean": 0.64,
            "generic_gate_mean": 0.02,
            "gate_separation": 0.62,
        }
    )
    assert not quality_gate_met(
        {
            "memory_gate_mean": 0.9,
            "generic_gate_mean": 0.04,
            "gate_separation": 0.86,
        }
    )


def test_phase_schedule_freezes_core_in_phase1() -> None:
    ds = make_dataset(n_mem=4, n_gen=2)
    trainer = MemoryTrainer(
        make_config(), ds, TrainSettings(epochs=20, learning_rate=0.01), device="cpu"
    )
    trainer.initialize_weights()
    trainer._apply_phase(1)
    assert trainer.model.up.requires_grad is False
    assert trainer.model.down.requires_grad is False
    assert trainer.model.gate_w.requires_grad is True
    assert trainer.model.gate_b.requires_grad is True
    trainer._apply_phase(2)
    assert trainer.model.up.requires_grad is True
    assert trainer.model.down.requires_grad is True


def test_dataset_sample_weights_roundtrip(tmp_path) -> None:
    ds = make_dataset(n_mem=3, n_gen=2)
    weights = np.asarray([1.5, 1.5, 1.5, 1.0, 1.0], dtype=np.float32)
    weighted = Dataset(
        base=ds.base,
        teacher=ds.teacher,
        kinds=ds.kinds,
        memory_ids=ds.memory_ids,
        layers=LAYERS,
        hidden=HIDDEN,
        sample_weights=weights,
    )
    path = tmp_path / "weighted.npz"
    weighted.save(path)
    loaded = Dataset.load(path)
    np.testing.assert_array_equal(loaded.sample_weights, weights)

    trainer = MemoryTrainer(
        make_config(), weighted, TrainSettings(epochs=1), device="cpu"
    )
    assert trainer._weights.shape == (weighted.size,)
    assert float(trainer._weights[0]) == pytest.approx(1.5)
    assert float(trainer._weights[-1]) == pytest.approx(1.0)


def test_two_phase_gate_separation_synthetic() -> None:
    """20-epoch synthetic run must separate memory and generic gates."""

    rng = np.random.default_rng(42)
    n_mem, n_gen = 32, 8
    num_layers, hidden = 4, 16
    base_mem = rng.normal(2.0, 0.1, size=(n_mem, num_layers, hidden)).astype(
        np.float32
    )
    base_gen = rng.normal(-2.0, 0.1, size=(n_gen, num_layers, hidden)).astype(
        np.float32
    )
    delta = rng.normal(0.0, 0.2, size=base_mem.shape).astype(np.float32)
    teacher_mem = base_mem + delta
    base = np.concatenate([base_mem, base_gen], axis=0)
    teacher = np.concatenate([teacher_mem, base_gen.copy()], axis=0)
    kinds = np.asarray(["memory"] * n_mem + ["generic"] * n_gen, dtype=str)
    memory_ids = np.asarray([f"m{i % 4}" for i in range(n_mem)] + [""] * n_gen)
    ds = Dataset(
        base=base,
        teacher=teacher,
        kinds=kinds,
        memory_ids=memory_ids,
        layers=(0, 1, 2, 3),
        hidden=hidden,
    )
    config = MemoryExpertConfig(layers=(0, 1, 2, 3), rank=4, hidden=hidden)
    settings = TrainSettings(
        epochs=20,
        learning_rate=0.01,
        generic_ratio=0.2,
        batch_size=16,
        seed=7,
    )
    trainer = MemoryTrainer(config, ds, settings, device="cpu")
    outcome = trainer.train(
        output_path=None, checkpoint_path=None, version="v2"
    )
    metrics = outcome.metrics
    assert metrics["memory_gate_mean"] > 0.70
    assert metrics["generic_gate_mean"] < 0.03
    assert metrics["gate_separation"] >= 0.60


def test_training_converges(tmp_path) -> None:
    ds = make_dataset()
    config = make_config()
    settings = TrainSettings(
        epochs=50,
        learning_rate=0.02,
        generic_ratio=0.2,
        batch_size=16,
        seed=1234,
    )
    trainer = MemoryTrainer(config, ds, settings, device="cpu")
    initial = trainer.evaluate()
    output = tmp_path / "memory.safetensors"
    checkpoint = tmp_path / "checkpoint.safetensors"
    history: list[float] = []
    outcome = trainer.train(
        output_path=output,
        checkpoint_path=checkpoint,
        version="v2",
        progress_callback=lambda p: history.append(p.loss),
    )
    final = trainer.evaluate()
    assert len(history) == 50
    assert outcome.metrics["loss"] < initial["loss"] * 0.7
    assert final["loss"] < initial["loss"]
    assert final["memory_gate_mean"] > final["generic_gate_mean"]
    assert outcome.metrics["memory_gate_mean"] > outcome.metrics["generic_gate_mean"]
    # Phase 1 and phase 2 use different loss scales; compare phase 2 only.
    first_phase2 = phase1_epoch_count(settings.epochs)
    assert history[-1] < history[first_phase2]

    mf = load_memory_file(output)
    assert mf.version == "v2"
    assert mf.layers == LAYERS
    assert mf.rank == RANK
    assert mf.hidden == HIDDEN
    assert mf.base_model == "synthetic"
    assert mf.epoch == 50
    assert mf.metrics["loss"] == pytest.approx(outcome.metrics["loss"])
    assert mf.metadata["format"] == "moemem-1"
    # Checkpoint + state are written and consistent.
    state = json.loads(state_path_for(checkpoint).read_text(encoding="utf-8"))
    assert state["epoch"] == 50
    assert state["partial"] is False
    assert state["next_epoch"] == 51
    assert checkpoint.exists()


def test_checkpoint_resume(tmp_path) -> None:
    ds = make_dataset(n_mem=8, n_gen=2)
    config = make_config()
    checkpoint = tmp_path / "checkpoint.safetensors"
    output = tmp_path / "memory.safetensors"

    trainer1 = MemoryTrainer(
        config, ds, TrainSettings(epochs=2, learning_rate=0.01, batch_size=16), device="cpu"
    )
    out1 = trainer1.train(output_path=None, checkpoint_path=checkpoint, version="v1")
    assert out1.epochs_run == 2
    assert out1.resumed is False
    state1 = json.loads(state_path_for(checkpoint).read_text(encoding="utf-8"))
    assert state1["epoch"] == 2
    weights_after_2 = trainer1.model.up.detach().clone()

    trainer2 = MemoryTrainer(
        config,
        ds,
        TrainSettings(epochs=4, learning_rate=0.01, batch_size=16, resume=True),
        device="cpu",
    )
    out2 = trainer2.train(output_path=output, checkpoint_path=checkpoint, version="v1")
    assert out2.resumed is True
    assert out2.start_epoch == 3
    assert out2.epochs_run == 2
    assert out2.epochs == 4
    state2 = json.loads(state_path_for(checkpoint).read_text(encoding="utf-8"))
    assert state2["epoch"] == 4
    assert state2["partial"] is False
    # Resume actually continued from the checkpoint weights (and kept training).
    np.testing.assert_allclose(
        trainer2.model.up.detach().numpy(),
        weights_after_2.numpy(),
        atol=0.05,
    )
    assert not np.array_equal(trainer2.model.up.detach().numpy(), weights_after_2.numpy())
    mf = load_memory_file(output)
    assert mf.epoch == 4
    assert mf.version == "v1"

    # Resuming an already finished checkpoint is a no-op that still writes output.
    trainer3 = MemoryTrainer(
        config,
        ds,
        TrainSettings(epochs=4, learning_rate=0.01, batch_size=16, resume=True),
        device="cpu",
    )
    out3 = trainer3.train(output_path=tmp_path / "again.safetensors", checkpoint_path=checkpoint)
    assert out3.resumed is True
    assert out3.epochs_run == 0
    assert out3.epochs == 4
    assert (tmp_path / "again.safetensors").exists()


def test_cancel_file_during_training_saves_checkpoint(tmp_path) -> None:
    ds = make_dataset(n_mem=8, n_gen=2)
    config = make_config()
    checkpoint = tmp_path / "checkpoint.safetensors"
    output = tmp_path / "memory.safetensors"
    cancel_file = tmp_path / "job.cancel"
    cancellation = Cancellation(cancel_file, install_signals=False)

    trainer = MemoryTrainer(
        config,
        ds,
        TrainSettings(epochs=10, learning_rate=0.01, batch_size=16),
        device="cpu",
    )

    def on_progress(progress) -> None:
        if progress.epoch == 2:
            cancel_file.write_text("cancel", encoding="utf-8")

    with pytest.raises(TrainingCancelled) as excinfo:
        trainer.train(
            output_path=output,
            checkpoint_path=checkpoint,
            cancel_check=cancellation.is_cancelled,
            progress_callback=on_progress,
        )
    exc = excinfo.value
    assert exc.checkpoint == str(checkpoint)
    assert exc.epoch == 2
    assert checkpoint.exists()
    state = json.loads(state_path_for(checkpoint).read_text(encoding="utf-8"))
    assert state["epoch"] == 2
    assert state["partial"] is True
    assert state["next_epoch"] == 3
    assert not output.exists()

    # Resuming after a cancellation continues at epoch 3.
    resumed = MemoryTrainer(
        config,
        ds,
        TrainSettings(epochs=4, learning_rate=0.01, batch_size=16, resume=True),
        device="cpu",
    )
    out = resumed.train(output_path=output, checkpoint_path=checkpoint)
    assert out.resumed is True
    assert out.start_epoch == 3
    assert out.epochs_run == 2
    assert out.epochs == 4
    assert output.exists()


def test_cancel_before_first_epoch(tmp_path) -> None:
    ds = make_dataset(n_mem=4, n_gen=1)
    config = make_config()
    checkpoint = tmp_path / "checkpoint.safetensors"
    trainer = MemoryTrainer(
        config, ds, TrainSettings(epochs=3, learning_rate=0.01), device="cpu"
    )
    with pytest.raises(TrainingCancelled) as excinfo:
        trainer.train(
            output_path=tmp_path / "out.safetensors",
            checkpoint_path=checkpoint,
            cancel_check=lambda: True,
        )
    assert excinfo.value.epoch == 0
    state = json.loads(state_path_for(checkpoint).read_text(encoding="utf-8"))
    assert state["epoch"] == 0
    assert state["partial"] is True


def test_resolve_device_fallback() -> None:
    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class BrokenTorch:
        cuda = FakeCuda()

        @staticmethod
        def ones(*args, **kwargs):
            raise RuntimeError("no kernel image is available")

    class FakeTensor:
        def __add__(self, other):
            return self

    class WorkingTorch:
        cuda = FakeCuda()

        @staticmethod
        def ones(*args, **kwargs):
            return FakeTensor()

    assert resolve_device(BrokenTorch(), None) == "cpu"
    assert resolve_device(WorkingTorch(), None) == "cuda"
    assert resolve_device(BrokenTorch(), "cpu") == "cpu"
    assert resolve_device(BrokenTorch(), "cuda") == "cuda"
