"""Shared exception types for the trainer package."""

from __future__ import annotations

from typing import Any


class MoememError(RuntimeError):
    """Base class for trainer errors."""


class PipelineError(MoememError):
    """Unexpected pipeline failure."""


class CaptureError(MoememError):
    """Capture-stage failure (engine status, flush, capture files)."""


class MemoryNotEnabledError(CaptureError):
    """The engine reports that the memory expert is not enabled."""


class DigestError(MoememError):
    """Digest model call or output parsing failure."""


class CancelledError(MoememError):
    """Job cancellation was requested."""


class TrainingCancelled(CancelledError):
    """Training was cancelled; carries the saved checkpoint information."""

    def __init__(
        self,
        message: str,
        *,
        checkpoint: str | None = None,
        epoch: int = 0,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.checkpoint = checkpoint
        self.epoch = epoch
        self.metrics = metrics or {}
