"""Dataset assembly and PyTorch training loop (CONTRACT.md section 3.3).

Training data is a :class:`Dataset` of captured layer inputs:

* ``base``    - ``[N, L, D]`` float32 base-model (no memory) activations
* ``teacher`` - ``[N, L, D]`` float32 teacher activations (memory samples) or
  the same as ``base`` (generic samples)
* ``kinds``   - ``"memory"`` or ``"generic"`` per sample
* ``memory_ids`` - owning memory id (``""`` for generic samples)

The loss implemented here is exactly the contract loss:

* memory: ``MSE(x_b + delta, x_t) / (mean((x_t - x_b)^2) + 1e-6)
  + 0.05 * BCE(gate, 0.5)``
* generic: ``generic_ratio * MSE(delta, 0) + 0.2 * BCE(gate, 0.0)``

Note on initialisation: :class:`~moemem_trainer.model.MemoryExpert` defaults to
zero-initialised ``up``/``down`` (as required by the weight format), but a
zero ``up`` *and* zero ``down`` has a vanishing gradient for both factors.  For
training we therefore use a small random init for ``up``/``down`` (allowed by
the contract: "up/down 零初始化（或小随机）") while keeping ``gate_w = 0`` and
``gate_b = -5.0``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import MoememError, TrainingCancelled
from .model import MemoryExpert, MemoryExpertConfig, utc_now_iso
from .weights import atomic_write_json, format_layers_csv

LOG = logging.getLogger("moemem_trainer")

KIND_MEMORY = "memory"
KIND_GENERIC = "generic"
KINDS = (KIND_MEMORY, KIND_GENERIC)

GATE_BCE_MEMORY = 0.05
GATE_BCE_GENERIC = 0.2
MEMORY_DENOM_EPS = 1e-6
STATE_FILENAME = "train-state.json"


# ---------------------------------------------------------------------------
# settings / dataset / result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TrainSettings:
    """Training hyper-parameters taken from ``job.settings``."""

    epochs: int = 60
    learning_rate: float = 1e-3
    generic_ratio: float = 0.2
    resume: bool = False
    batch_size: int = 16
    weight_decay: float = 1e-4
    seed: int = 1234
    checkpoint_every: int = 1
    device: str | None = None
    init_std: float | None = None

    def __post_init__(self) -> None:
        self.epochs = int(self.epochs)
        self.learning_rate = float(self.learning_rate)
        self.generic_ratio = float(self.generic_ratio)
        self.batch_size = int(self.batch_size)
        self.weight_decay = float(self.weight_decay)
        self.seed = int(self.seed)
        self.checkpoint_every = int(self.checkpoint_every)
        self.resume = bool(self.resume)
        if self.epochs < 0:
            raise MoememError("settings.epochs must be >= 0")
        if self.learning_rate <= 0:
            raise MoememError("settings.learning_rate must be > 0")
        if self.generic_ratio < 0:
            raise MoememError("settings.generic_ratio must be >= 0")
        if self.batch_size < 1:
            raise MoememError("settings.batch_size must be >= 1")
        if self.checkpoint_every < 1:
            raise MoememError("settings.checkpoint_every must be >= 1")

    @classmethod
    def from_job(cls, settings: Mapping[str, Any] | None) -> "TrainSettings":
        raw = dict(settings or {})
        known = {
            "epochs",
            "learning_rate",
            "generic_ratio",
            "resume",
            "batch_size",
            "weight_decay",
            "seed",
            "checkpoint_every",
            "device",
            "init_std",
        }
        kwargs = {key: raw[key] for key in known if key in raw and raw[key] is not None}
        if "resume" in kwargs:
            kwargs["resume"] = bool(kwargs["resume"])
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "generic_ratio": self.generic_ratio,
            "resume": self.resume,
            "batch_size": self.batch_size,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
            "checkpoint_every": self.checkpoint_every,
            "device": self.device,
            "init_std": self.init_std,
        }


@dataclass
class Dataset:
    """Captured training dataset (also the on-disk ``dataset.npz`` format)."""

    base: np.ndarray
    teacher: np.ndarray
    kinds: np.ndarray
    memory_ids: np.ndarray
    layers: tuple[int, ...]
    hidden: int
    queries: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.base = np.ascontiguousarray(self.base, dtype=np.float32)
        self.teacher = np.ascontiguousarray(self.teacher, dtype=np.float32)
        self.kinds = np.asarray(self.kinds, dtype=str)
        self.memory_ids = np.asarray(self.memory_ids, dtype=str)
        self.layers = tuple(int(layer) for layer in self.layers)
        self.hidden = int(self.hidden)
        if self.queries is not None:
            self.queries = np.asarray(self.queries, dtype=str)
        self.validate()

    def validate(self) -> None:
        if self.base.ndim != 3 or self.teacher.shape != self.base.shape:
            raise MoememError(
                "dataset base/teacher must both be [N, L, D] with identical shapes "
                f"(got {self.base.shape} and {self.teacher.shape})"
            )
        n, n_layers, hidden = self.base.shape
        if n < 1:
            raise MoememError("dataset is empty")
        if n_layers != len(self.layers):
            raise MoememError(
                f"dataset has {n_layers} layer(s) but layers={list(self.layers)}"
            )
        if hidden != self.hidden:
            raise MoememError(
                f"dataset hidden dimension {hidden} does not match hidden={self.hidden}"
            )
        if len(self.kinds) != n or len(self.memory_ids) != n:
            raise MoememError("dataset kinds/memory_ids length does not match samples")
        if self.queries is not None and len(self.queries) != n:
            raise MoememError("dataset queries length does not match samples")
        unknown = sorted({k for k in self.kinds.tolist() if k not in KINDS})
        if unknown:
            raise MoememError(f"dataset has unknown sample kinds: {unknown}")
        if not np.isfinite(self.base).all() or not np.isfinite(self.teacher).all():
            raise MoememError("dataset contains NaN or Inf values")

    @property
    def size(self) -> int:
        return int(self.base.shape[0])

    @property
    def num_layers(self) -> int:
        return int(self.base.shape[1])

    @property
    def memory_count(self) -> int:
        return int(np.count_nonzero(self.kinds == KIND_MEMORY))

    @property
    def generic_count(self) -> int:
        return int(np.count_nonzero(self.kinds == KIND_GENERIC))

    def save(self, path: str | os.PathLike[str]) -> str:
        """Atomically write ``dataset.npz`` (tmp file + rename)."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        arrays: dict[str, np.ndarray] = {
            "base": self.base.astype(np.float32, copy=False),
            "teacher": self.teacher.astype(np.float32, copy=False),
            "kinds": self.kinds,
            "memory_ids": self.memory_ids,
            "layers": np.asarray(self.layers, dtype=np.int64),
            "hidden": np.asarray(self.hidden, dtype=np.int64),
        }
        if self.queries is not None:
            arrays["queries"] = self.queries
        try:
            with open(tmp, "wb") as handle:
                np.savez(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return str(target)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "Dataset":
        with np.load(path, allow_pickle=False) as data:
            required = ("base", "teacher", "kinds", "memory_ids", "layers")
            missing = [key for key in required if key not in data]
            if missing:
                raise MoememError(f"dataset {path} is missing arrays: {missing}")
            base = np.asarray(data["base"], dtype=np.float32)
            teacher = np.asarray(data["teacher"], dtype=np.float32)
            kinds = np.asarray(data["kinds"]).astype(str)
            memory_ids = np.asarray(data["memory_ids"]).astype(str)
            layers = tuple(int(x) for x in np.asarray(data["layers"]).tolist())
            if "hidden" in data:
                hidden = int(np.asarray(data["hidden"]).reshape(-1)[0])
            else:
                hidden = int(base.shape[2]) if base.ndim == 3 else 0
            queries = (
                np.asarray(data["queries"]).astype(str)
                if "queries" in data
                else None
            )
        return cls(
            base=base,
            teacher=teacher,
            kinds=kinds,
            memory_ids=memory_ids,
            layers=layers,
            hidden=hidden,
            queries=queries,
        )


@dataclass
class TrainProgress:
    epoch: int
    epochs: int
    loss: float
    memory_gate_mean: float
    generic_gate_mean: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "epochs": self.epochs,
            "loss": self.loss,
            "memory_gate_mean": self.memory_gate_mean,
            "generic_gate_mean": self.generic_gate_mean,
        }


@dataclass
class TrainOutcome:
    output: str
    checkpoint: str
    metrics: dict[str, float]
    epochs: int
    epochs_run: int
    start_epoch: int
    resumed: bool
    cancelled: bool = False
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "checkpoint": self.checkpoint,
            "metrics": dict(self.metrics),
            "epochs": self.epochs,
            "epochs_run": self.epochs_run,
            "start_epoch": self.start_epoch,
            "resumed": self.resumed,
            "cancelled": self.cancelled,
            "elapsed_s": self.elapsed_s,
        }


def state_path_for(checkpoint_path: str | os.PathLike[str]) -> Path:
    """``train-state.json`` lives next to the checkpoint safetensors file."""

    return Path(checkpoint_path).parent / STATE_FILENAME


# ---------------------------------------------------------------------------
# torch helpers
# ---------------------------------------------------------------------------

_TORCH: Any | None = None


def import_torch() -> Any:
    """Import torch lazily so non-training modules do not require it."""

    global _TORCH
    if _TORCH is None:
        try:
            import torch  # type: ignore
        except Exception as exc:  # pragma: no cover - torch is a dependency
            raise MoememError(f"PyTorch is required for training: {exc}") from exc
        _TORCH = torch
    return _TORCH


def resolve_device(torch: Any, requested: str | None = None) -> str:
    """Return the training device.

    An explicit device string wins.  Otherwise CUDA is used when available
    *and* a tiny kernel actually runs on it; some CUDA builds report a device
    whose compute capability is not covered by the installed kernels, which
    would otherwise fail later during training.  In that case we fall back to
    CPU with a warning.
    """

    if requested:
        return str(requested)
    if torch.cuda.is_available():
        try:
            probe = torch.ones(1, device="cuda") + 1
            del probe
            return "cuda"
        except Exception as exc:
            LOG.warning("CUDA is reported available but unusable (%s); using CPU", exc)
    return "cpu"


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------


class MemoryTrainer:
    """Full-batch/mini-batch AdamW trainer over all memory layers."""

    def __init__(
        self,
        config: MemoryExpertConfig,
        dataset: Dataset,
        settings: TrainSettings | None = None,
        *,
        device: str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.torch = import_torch()
        torch = self.torch
        self.config = config
        self.dataset = dataset
        self.settings = settings or TrainSettings()
        self.logger = logger or LOG
        if tuple(dataset.layers) != tuple(config.layers):
            raise MoememError(
                f"dataset layers {list(dataset.layers)} do not match config layers "
                f"{list(config.layers)}"
            )
        if dataset.hidden != config.hidden:
            raise MoememError(
                f"dataset hidden {dataset.hidden} does not match config hidden "
                f"{config.hidden}"
            )
        if dataset.memory_count == 0:
            raise MoememError("dataset has no memory samples; cannot train")
        chosen = device or resolve_device(torch, self.settings.device)
        self.device = torch.device(chosen)
        self.model = MemoryExpert(config).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.settings.learning_rate,
            weight_decay=self.settings.weight_decay,
        )
        self._base = torch.from_numpy(dataset.base).to(self.device)
        self._teacher = torch.from_numpy(dataset.teacher).to(self.device)
        self._is_memory = torch.from_numpy(
            np.ascontiguousarray(dataset.kinds == KIND_MEMORY)
        ).to(self.device)
        self._is_generic = torch.from_numpy(
            np.ascontiguousarray(dataset.kinds == KIND_GENERIC)
        ).to(self.device)
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(self.settings.seed + 17)
        self._initialized = False
        self.last_metrics: dict[str, float] = {}

    # -- initialisation ---------------------------------------------------

    def initialize_weights(self) -> None:
        """Small random ``up``/``down`` init, zero gate weights, gate_b=-5."""

        torch = self.torch
        std = (
            float(self.settings.init_std)
            if self.settings.init_std is not None
            else 1.0 / math.sqrt(self.config.hidden)
        )
        torch.manual_seed(self.settings.seed)
        with torch.no_grad():
            self.model.up.normal_(0.0, std)
            self.model.down.normal_(0.0, std)
            self.model.gate_w.zero_()
            self.model.gate_b.fill_(-5.0)
        self._initialized = True

    # -- loss -------------------------------------------------------------

    def _loss_terms(
        self, base: Any, teacher: Any, is_memory: Any, is_generic: Any
    ) -> tuple[Any, dict[str, float]]:
        torch = self.torch
        gated, gate = self.model.forward_all(base)
        total = gate.new_zeros(())
        stats: dict[str, float] = {
            "loss": 0.0,
            "memory_mse": 0.0,
            "memory_loss": 0.0,
            "memory_gate_mean": 0.0,
            "generic_mse": 0.0,
            "generic_loss": 0.0,
            "generic_gate_mean": 0.0,
        }
        if bool(is_memory.any()):
            diff = teacher[is_memory] - base[is_memory]
            pred = gated[is_memory]
            mse = torch.mean((pred - diff) ** 2)
            denom = torch.mean(diff**2) + MEMORY_DENOM_EPS
            gate_mem = gate[is_memory]
            bce_mem = torch.nn.functional.binary_cross_entropy(
                gate_mem, torch.full_like(gate_mem, 0.5)
            )
            mem_loss = mse / denom + GATE_BCE_MEMORY * bce_mem
            total = total + mem_loss
            stats["memory_mse"] = float(mse.detach().item())
            stats["memory_loss"] = float(mem_loss.detach().item())
            stats["memory_gate_mean"] = float(gate_mem.detach().mean().item())
        if bool(is_generic.any()):
            pred_gen = gated[is_generic]
            gen_mse = torch.mean(pred_gen**2)
            gate_gen = gate[is_generic]
            bce_gen = torch.nn.functional.binary_cross_entropy(
                gate_gen, torch.zeros_like(gate_gen)
            )
            gen_branch = self.settings.generic_ratio * gen_mse + GATE_BCE_GENERIC * bce_gen
            total = total + gen_branch
            stats["generic_mse"] = float(gen_mse.detach().item())
            stats["generic_loss"] = float(gen_branch.detach().item())
            stats["generic_gate_mean"] = float(gate_gen.detach().mean().item())
        stats["loss"] = float(total.detach().item())
        return total, stats

    def evaluate(self) -> dict[str, float]:
        """Full-dataset loss/gate metrics without gradients."""

        torch = self.torch
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                _, stats = self._loss_terms(
                    self._base, self._teacher, self._is_memory, self._is_generic
                )
        finally:
            self.model.train(was_training)
        return stats

    def _public_metrics(self, epoch: int, stats: Mapping[str, float]) -> dict[str, float]:
        return {
            "loss": float(stats.get("loss", 0.0)),
            "memory_gate_mean": float(stats.get("memory_gate_mean", 0.0)),
            "generic_gate_mean": float(stats.get("generic_gate_mean", 0.0)),
            "epochs": int(epoch),
        }

    # -- checkpoints ------------------------------------------------------

    def _write_checkpoint(
        self,
        checkpoint_path: Path,
        epoch: int,
        metrics: Mapping[str, float],
        *,
        partial: bool,
        version: str,
    ) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_safetensors(
            checkpoint_path,
            version=version,
            created=utc_now_iso(),
            epoch=int(epoch),
            metrics=dict(metrics),
            base_model=self.config.base_model,
        )
        state = {
            "epoch": int(epoch),
            "partial": bool(partial),
            "metrics": dict(metrics),
            "epochs": int(self.settings.epochs),
            "next_epoch": int(epoch) + 1,
            "version": version,
            "layers": list(self.config.layers),
            "rank": int(self.config.rank),
            "hidden": int(self.config.hidden),
            "base_model": self.config.base_model,
            "updated_at": utc_now_iso(),
        }
        atomic_write_json(state_path_for(checkpoint_path), state)

    def _load_checkpoint(
        self, checkpoint_path: Path, version: str
    ) -> tuple[int, dict[str, float], bool]:
        memory_file = self.model.load_safetensors(checkpoint_path, strict_config=True)
        epoch = int(memory_file.epoch or 0)
        metrics: dict[str, float] = {}
        partial = False
        state_file = state_path_for(checkpoint_path)
        if state_file.exists():
            try:
                state = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self.logger.warning("ignoring unreadable %s: %s", state_file, exc)
                state = {}
            if isinstance(state, dict):
                if "epoch" in state:
                    try:
                        epoch = int(state["epoch"])
                    except (TypeError, ValueError):
                        pass
                if isinstance(state.get("metrics"), dict):
                    metrics = dict(state["metrics"])
                partial = bool(state.get("partial", False))
        if not metrics and memory_file.metrics:
            metrics = dict(memory_file.metrics)
        return epoch, metrics, partial

    # -- training ---------------------------------------------------------

    def train(
        self,
        *,
        output_path: str | os.PathLike[str] | None,
        checkpoint_path: str | os.PathLike[str] | None = None,
        version: str | None = None,
        resume: bool | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[TrainProgress], None] | None = None,
    ) -> TrainOutcome:
        """Run (or resume) training, save checkpoints and the final weights."""

        torch = self.torch
        version = version or self.config.version or "v1"
        resume = self.settings.resume if resume is None else bool(resume)
        checkpoint = Path(checkpoint_path) if checkpoint_path else None
        started = time.monotonic()
        epochs_total = self.settings.epochs
        start_epoch = 1
        resumed = False
        last_metrics: dict[str, float] = {}
        final_epoch = 0

        if resume and checkpoint is not None and checkpoint.exists():
            epoch_done, metrics_done, partial = self._load_checkpoint(checkpoint, version)
            start_epoch = epoch_done + 1
            resumed = True
            last_metrics = self._public_metrics(epoch_done, metrics_done)
            final_epoch = epoch_done
            self._initialized = True
            self.logger.info(
                "resuming from checkpoint %s at epoch %d%s",
                checkpoint,
                epoch_done,
                " (partial)" if partial else "",
            )
        elif resume and checkpoint is not None:
            self.logger.warning("resume requested but %s does not exist; starting fresh", checkpoint)
        if not self._initialized:
            self.initialize_weights()

        if start_epoch > epochs_total:
            # Already finished in a previous run.
            if not last_metrics:
                last_metrics = self._public_metrics(final_epoch, self.evaluate())
            outcome = self._finish(
                output_path=output_path,
                checkpoint=checkpoint,
                version=version,
                metrics=last_metrics,
                final_epoch=final_epoch,
                epochs_run=0,
                start_epoch=start_epoch,
                resumed=resumed,
                started=started,
            )
            return outcome

        n = self.dataset.size
        batch_size = max(1, min(self.settings.batch_size, n))
        for epoch in range(start_epoch, epochs_total + 1):
            if cancel_check is not None and cancel_check():
                stats = self.evaluate()
                metrics = self._public_metrics(epoch - 1, stats)
                self._save_ckpt(checkpoint, epoch - 1, metrics, partial=True, version=version)
                self.last_metrics = metrics
                raise TrainingCancelled(
                    f"cancelled before epoch {epoch}",
                    checkpoint=str(checkpoint) if checkpoint else None,
                    epoch=epoch - 1,
                    metrics=metrics,
                )

            self.model.train()
            permutation = torch.randperm(n, generator=self._generator)
            cancelled = False
            for offset in range(0, n, batch_size):
                indices = permutation[offset : offset + batch_size].to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                loss, _stats = self._loss_terms(
                    self._base[indices],
                    self._teacher[indices],
                    self._is_memory[indices],
                    self._is_generic[indices],
                )
                loss.backward()
                self.optimizer.step()
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    break

            stats = self.evaluate()
            metrics = self._public_metrics(epoch, stats)
            last_metrics = metrics
            self.last_metrics = metrics
            final_epoch = epoch

            if checkpoint is not None and (
                epoch % self.settings.checkpoint_every == 0 or epoch == epochs_total or cancelled
            ):
                self._save_ckpt(
                    checkpoint, epoch, metrics, partial=cancelled, version=version
                )

            if progress_callback is not None:
                progress_callback(
                    TrainProgress(
                        epoch=epoch,
                        epochs=epochs_total,
                        loss=metrics["loss"],
                        memory_gate_mean=metrics["memory_gate_mean"],
                        generic_gate_mean=metrics["generic_gate_mean"],
                    )
                )
            self.logger.info(
                "epoch %d/%d loss=%.6f memory_gate=%.6f generic_gate=%.6f",
                epoch,
                epochs_total,
                metrics["loss"],
                metrics["memory_gate_mean"],
                metrics["generic_gate_mean"],
            )

            if cancelled:
                raise TrainingCancelled(
                    f"cancelled during epoch {epoch}",
                    checkpoint=str(checkpoint) if checkpoint else None,
                    epoch=epoch,
                    metrics=metrics,
                )

        return self._finish(
            output_path=output_path,
            checkpoint=checkpoint,
            version=version,
            metrics=last_metrics,
            final_epoch=final_epoch,
            epochs_run=max(0, final_epoch - start_epoch + 1),
            start_epoch=start_epoch,
            resumed=resumed,
            started=started,
        )

    def _save_ckpt(
        self,
        checkpoint: Path | None,
        epoch: int,
        metrics: Mapping[str, float],
        *,
        partial: bool,
        version: str,
    ) -> None:
        if checkpoint is None:
            return
        self._write_checkpoint(
            checkpoint, epoch, metrics, partial=partial, version=version
        )

    def _finish(
        self,
        *,
        output_path: str | os.PathLike[str] | None,
        checkpoint: Path | None,
        version: str,
        metrics: Mapping[str, float],
        final_epoch: int,
        epochs_run: int,
        start_epoch: int,
        resumed: bool,
        started: float,
    ) -> TrainOutcome:
        public_metrics = self._public_metrics(final_epoch, metrics)
        if output_path is not None:
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            self.model.save_safetensors(
                output,
                version=version,
                created=utc_now_iso(),
                epoch=final_epoch,
                metrics=public_metrics,
                base_model=self.config.base_model,
            )
        return TrainOutcome(
            output=str(output_path) if output_path is not None else "",
            checkpoint=str(checkpoint) if checkpoint is not None else "",
            metrics=public_metrics,
            epochs=final_epoch,
            epochs_run=epochs_run,
            start_epoch=start_epoch,
            resumed=resumed,
            elapsed_s=time.monotonic() - started,
        )


def train_from_dataset(
    config: MemoryExpertConfig,
    dataset: Dataset,
    settings: TrainSettings,
    *,
    output_path: str | os.PathLike[str] | None,
    checkpoint_path: str | os.PathLike[str] | None,
    version: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[TrainProgress], None] | None = None,
    device: str | None = None,
) -> TrainOutcome:
    """Convenience wrapper used by the pipeline and tests."""

    trainer = MemoryTrainer(config, dataset, settings, device=device)
    return trainer.train(
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        version=version,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
    )
