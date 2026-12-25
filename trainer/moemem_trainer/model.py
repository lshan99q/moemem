"""PyTorch memory-expert module (CONTRACT.md section 1).

All layers are stored in vectorised parameter tensors so that training can run
without per-layer Python loops:

=================  ===========================
parameter          shape
=================  ===========================
``up``             ``[L, rank, hidden]``
``down``           ``[L, hidden, rank]``
``gate_w``         ``[L, hidden]``
``gate_b``         ``[L]``
=================  ===========================

For layer input ``x`` the memory delta is::

    gate  = sigmoid(dot(gate_w, x) / sqrt(hidden) + gate_b)
    h     = silu(up @ x)
    delta = gate * (down @ h)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .weights import (
    MemoryFile,
    MemoryFormatError,
    format_layers_csv,
    format_layers_range,
    load_memory_file,
    memory_metadata,
    parse_layers,
    save_safetensors,
    validate_memory_file,
)


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class MemoryExpertConfig:
    """Geometry and metadata of a memory-expert checkpoint."""

    layers: tuple[int, ...]
    rank: int
    hidden: int
    base_model: str = ""
    version: str = "v1"

    def __post_init__(self) -> None:
        self.layers = tuple(int(x) for x in self.layers)
        if not self.layers:
            raise MemoryFormatError("layers must not be empty")
        if len(set(self.layers)) != len(self.layers):
            raise MemoryFormatError("layers must be unique")
        self.layers = tuple(sorted(self.layers))
        self.rank = int(self.rank)
        self.hidden = int(self.hidden)
        if self.rank <= 0 or self.hidden <= 0:
            raise MemoryFormatError(
                f"rank and hidden must be positive (rank={self.rank}, hidden={self.hidden})"
            )

    @classmethod
    def from_spec(
        cls,
        layers: str | Sequence[int],
        rank: int,
        hidden: int,
        *,
        base_model: str = "",
        version: str = "v1",
    ) -> "MemoryExpertConfig":
        """Build a config from a layer spec such as ``"20-35"``."""

        return cls(
            layers=parse_layers(layers),
            rank=int(rank),
            hidden=int(hidden),
            base_model=str(base_model),
            version=str(version),
        )

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, str]) -> "MemoryExpertConfig":
        """Build a config from memory-file metadata."""

        if metadata.get("format") not in (None, "moemem-1"):
            raise MemoryFormatError(f"unsupported format {metadata.get('format')!r}")
        return cls(
            layers=parse_layers(metadata["layers"]),
            rank=int(metadata["rank"]),
            hidden=int(metadata["hidden"]),
            base_model=str(metadata.get("base_model", "")),
            version=str(metadata.get("version", "v1")),
        )

    def layers_range(self) -> str:
        """``"20-35"`` when contiguous, otherwise a comma list."""

        return format_layers_range(self.layers)

    def layers_csv(self) -> str:
        """``"20,21,...,35"`` as used in file metadata."""

        return format_layers_csv(self.layers)

    @property
    def num_layers(self) -> int:
        return len(self.layers)


class MemoryExpert(nn.Module):
    """Vectorised per-layer memory experts.

    Parameters follow the v2 specification: ``up`` is a small normal
    (``std = 1 / sqrt(hidden)``), ``down`` is zero-initialised, ``gate_w`` is
    zero and ``gate_b`` = -2.0.  With a zero ``down`` the initial delta is
    exactly zero while ``down`` still receives a non-zero gradient through the
    SiLU-activated hidden state.
    """

    def __init__(
        self,
        config: MemoryExpertConfig,
        *,
        dtype: torch.dtype = torch.float32,
        gate_b_init: float = -2.0,
        up_init: str = "normal",
    ):
        super().__init__()
        self.config = config
        self.dtype = dtype
        num_layers = config.num_layers
        self.up = nn.Parameter(
            torch.empty(num_layers, config.rank, config.hidden, dtype=dtype)
        )
        if up_init == "kaiming":
            # Kaiming normal with fan_in = hidden, matching the SiLU input.
            nn.init.kaiming_normal_(self.up, a=0.0, mode="fan_in", nonlinearity="relu")
        elif up_init == "normal":
            nn.init.normal_(self.up, mean=0.0, std=1.0 / math.sqrt(config.hidden))
        else:
            raise ValueError(f"unsupported up_init: {up_init!r}")
        self.down = nn.Parameter(
            torch.zeros(num_layers, config.hidden, config.rank, dtype=dtype)
        )
        self.gate_w = nn.Parameter(torch.zeros(num_layers, config.hidden, dtype=dtype))
        self.gate_b = nn.Parameter(torch.full((num_layers,), float(gate_b_init), dtype=dtype))
        self._layer_pos = {layer: idx for idx, layer in enumerate(config.layers)}

    # -- helpers ---------------------------------------------------------

    def layer_position(self, layer: int) -> int:
        """Index of ``layer`` inside the parameter tensors."""

        try:
            return self._layer_pos[int(layer)]
        except KeyError as exc:
            raise KeyError(
                f"layer {layer} is not a memory layer (layers={self.config.layers_range()})"
            ) from exc

    @property
    def num_layers(self) -> int:
        return self.config.num_layers

    @property
    def hidden(self) -> int:
        return self.config.hidden

    @property
    def rank(self) -> int:
        return self.config.rank

    @property
    def layers(self) -> tuple[int, ...]:
        return self.config.layers

    # -- vectorised (all layers) forward --------------------------------

    def gate_logits_all(self, x: torch.Tensor) -> torch.Tensor:
        """Gate pre-activation for ``x`` shaped ``[..., L, D]`` -> ``[..., L]``."""

        scale = 1.0 / math.sqrt(self.config.hidden)
        return torch.einsum("...ld,ld->...l", x, self.gate_w) * scale + self.gate_b

    def gate_all(self, x: torch.Tensor) -> torch.Tensor:
        """Gate values for ``x`` shaped ``[..., L, D]`` -> ``[..., L]``."""

        return torch.sigmoid(self.gate_logits_all(x))

    def raw_delta_all(self, x: torch.Tensor) -> torch.Tensor:
        """Ungated ``down @ silu(up @ x)`` for ``x`` shaped ``[..., L, D]``."""

        h = torch.einsum("...ld,lrd->...lr", x, self.up)
        h = torch.nn.functional.silu(h)
        return torch.einsum("...lr,ldr->...ld", h, self.down)

    def forward_all(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(delta, gate)`` for ``x`` shaped ``[N, L, D]``."""

        gate = self.gate_all(x)
        raw = self.raw_delta_all(x)
        return gate.unsqueeze(-1) * raw, gate

    def apply_all(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the memory delta to ``x`` shaped ``[N, L, D]``."""

        delta, _ = self.forward_all(x)
        return x + delta

    # -- single-layer forward -------------------------------------------

    def gate_logits_layer(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Gate pre-activation for one layer; ``x`` shaped ``[..., D]``."""

        pos = self.layer_position(layer)
        scale = 1.0 / math.sqrt(self.config.hidden)
        return torch.einsum("...d,d->...", x, self.gate_w[pos]) * scale + self.gate_b[pos]

    def gate(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Gate value for one layer; ``x`` shaped ``[..., D]``."""

        return torch.sigmoid(self.gate_logits_layer(x, layer))

    def raw_delta(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Ungated ``down @ silu(up @ x)`` for one layer."""

        pos = self.layer_position(layer)
        h = torch.einsum("...d,rd->...r", x, self.up[pos])
        h = torch.nn.functional.silu(h)
        return torch.einsum("...r,dr->...d", h, self.down[pos])

    def delta(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Gated memory delta ``gate * down @ (up @ x)`` for one layer."""

        pos = self.layer_position(layer)
        gate = torch.sigmoid(
            torch.einsum("...d,d->...", x, self.gate_w[pos])
            / math.sqrt(self.config.hidden)
            + self.gate_b[pos]
        )
        raw = self.raw_delta(x, layer)
        return gate.unsqueeze(-1) * raw

    def forward(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Module forward: gated memory delta for layer ``layer``."""

        return self.delta(x, layer)

    def apply(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Return ``x + delta`` for one layer (not in-place)."""

        return x + self.delta(x, layer)

    # -- serialization ---------------------------------------------------

    @torch.no_grad()
    def state_tensors(self) -> dict[str, np.ndarray]:
        """Return the memory-format tensor dict (F16 weights, F32 gate_b)."""

        up = self.up.detach().to("cpu", torch.float32).numpy()
        down = self.down.detach().to("cpu", torch.float32).numpy()
        gate_w = self.gate_w.detach().to("cpu", torch.float32).numpy()
        gate_b = self.gate_b.detach().to("cpu", torch.float32).numpy()
        tensors: dict[str, np.ndarray] = {}
        for pos, layer in enumerate(self.config.layers):
            tensors[f"layers.{layer}.up"] = np.ascontiguousarray(
                up[pos].astype(np.float16)
            )
            tensors[f"layers.{layer}.down"] = np.ascontiguousarray(
                down[pos].astype(np.float16)
            )
            tensors[f"layers.{layer}.gate_w"] = np.ascontiguousarray(
                gate_w[pos].astype(np.float16)
            )
            tensors[f"layers.{layer}.gate_b"] = np.ascontiguousarray(
                gate_b[pos].astype(np.float32).reshape(1)
            )
        return tensors

    def save_safetensors(
        self,
        path: str | os.PathLike[str],
        *,
        version: str | None = None,
        created: str | None = None,
        epoch: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        base_model: str | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> int:
        """Atomically save weights + metadata in the memory format.

        Returns the file size in bytes.
        """

        tensors = self.state_tensors()
        meta = memory_metadata(
            version=version if version is not None else self.config.version,
            layers=self.config.layers,
            rank=self.config.rank,
            hidden=self.config.hidden,
            base_model=base_model if base_model is not None else self.config.base_model,
            created=created if created is not None else utc_now_iso(),
            epoch=epoch,
            metrics=metrics,
            extra=extra,
        )
        validate_memory_file(tensors, meta)
        return save_safetensors(path, tensors, meta)

    def load_safetensors(
        self,
        path: str | os.PathLike[str],
        *,
        strict_config: bool = True,
    ) -> MemoryFile:
        """Load weights from a memory file into this module.

        Raises :class:`MemoryFormatError` when the file geometry does not match
        this module's config (when ``strict_config`` is true).
        """

        mf = load_memory_file(path)
        if strict_config:
            if mf.layers != self.config.layers:
                raise MemoryFormatError(
                    f"checkpoint layers {mf.layers} do not match config layers {self.config.layers}"
                )
            if mf.rank != self.config.rank:
                raise MemoryFormatError(
                    f"checkpoint rank {mf.rank} does not match config rank {self.config.rank}"
                )
            if mf.hidden != self.config.hidden:
                raise MemoryFormatError(
                    f"checkpoint hidden {mf.hidden} does not match config hidden {self.config.hidden}"
                )
        up = np.stack(
            [mf.tensors[f"layers.{layer}.up"].astype(np.float32) for layer in self.config.layers]
        )
        down = np.stack(
            [mf.tensors[f"layers.{layer}.down"].astype(np.float32) for layer in self.config.layers]
        )
        gate_w = np.stack(
            [mf.tensors[f"layers.{layer}.gate_w"].astype(np.float32) for layer in self.config.layers]
        )
        gate_b = np.stack(
            [
                mf.tensors[f"layers.{layer}.gate_b"].astype(np.float32).reshape(())
                for layer in self.config.layers
            ]
        )
        with torch.no_grad():
            self.up.copy_(torch.from_numpy(up).to(self.up.device, self.up.dtype))
            self.down.copy_(torch.from_numpy(down).to(self.down.device, self.down.dtype))
            self.gate_w.copy_(torch.from_numpy(gate_w).to(self.gate_w.device, self.gate_w.dtype))
            self.gate_b.copy_(torch.from_numpy(gate_b).to(self.gate_b.device, self.gate_b.dtype))
        return mf

    @classmethod
    def from_safetensors(
        cls,
        path: str | os.PathLike[str],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> tuple["MemoryExpert", MemoryFile]:
        """Construct a module from a memory file and load its weights."""

        mf = load_memory_file(path)
        config = MemoryExpertConfig(
            layers=mf.layers,
            rank=mf.rank,
            hidden=mf.hidden,
            base_model=mf.base_model,
            version=mf.version,
        )
        model = cls(config, dtype=dtype)
        model.load_safetensors(path)
        model.to(device)
        return model, mf
