"""Cancellation token: SIGINT/SIGTERM flag plus cancel-file polling."""

from __future__ import annotations

import os
import signal
import threading
from pathlib import Path
from typing import Any


class Cancellation:
    """Tracks cancellation requests from signals and a cancel marker file.

    The token is callable (``token()``) so it can be passed directly as a
    ``cancel_check`` to the capture/training helpers.
    """

    def __init__(
        self,
        cancel_file: str | os.PathLike[str] | None = None,
        *,
        install_signals: bool = True,
    ) -> None:
        self.cancel_file = Path(cancel_file) if cancel_file else None
        self.install_signals = install_signals
        self._flag = False
        self._lock = threading.Lock()
        self._old_handlers: dict[int, Any] = {}
        self._installed = False

    # -- signal handling --------------------------------------------------

    def _handle_signal(self, signum: int, frame: Any) -> None:  # noqa: ARG002
        with self._lock:
            self._flag = True

    def install(self) -> bool:
        """Install SIGINT/SIGTERM handlers (main thread only)."""

        if not self.install_signals or self._installed:
            return self._installed
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                self._old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)
            self._installed = True
        except (ValueError, OSError):
            # Not in the main thread (or signals unsupported): cancel-file only.
            self._restore_handlers()
            self._installed = False
        return self._installed

    def _restore_handlers(self) -> None:
        for sig, handler in self._old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError, TypeError):
                pass
        self._old_handlers.clear()

    def uninstall(self) -> None:
        if self._installed:
            self._restore_handlers()
            self._installed = False

    # -- polling ----------------------------------------------------------

    def request(self) -> None:
        with self._lock:
            self._flag = True

    @property
    def signal_requested(self) -> bool:
        with self._lock:
            return self._flag

    def is_cancelled(self) -> bool:
        if self.signal_requested:
            return True
        if self.cancel_file is not None:
            try:
                if self.cancel_file.exists():
                    self.request()
                    return True
            except OSError:
                pass
        return False

    def __call__(self) -> bool:
        return self.is_cancelled()

    # -- context manager --------------------------------------------------

    def __enter__(self) -> "Cancellation":
        self.install()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()
