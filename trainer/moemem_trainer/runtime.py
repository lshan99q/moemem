"""Runtime indirection for HTTP, subprocesses, clock and event emission.

The pipeline, capture and digest code use a :class:`Runtime` instead of calling
``net``/``proc``/``time`` directly.  Production uses the default
implementation; tests inject a fake runtime to avoid real network or
subprocesses.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, Mapping

from . import net, proc

LOG = logging.getLogger("moemem_trainer")


class Runtime:
    """Default runtime backed by stdlib urllib/subprocess."""

    def __init__(self) -> None:
        self.logger = LOG

    # -- HTTP ------------------------------------------------------------

    def http_request(
        self,
        method: str,
        url: str,
        payload: Any | None = None,
        *,
        api_key: str = "",
        timeout: float = 30.0,
    ) -> net.HttpResponse:
        return net.http_request(
            method, url, payload, api_key=api_key, timeout=timeout
        )

    # -- subprocesses ----------------------------------------------------

    def run_script(
        self,
        script: str,
        *,
        env: Mapping[str, str | None] | None = None,
        timeout: float = proc.DEFAULT_SCRIPT_TIMEOUT_S,
        cwd: str | os.PathLike[str] | None = None,
    ) -> None:
        proc.run_script(script, env=env, timeout=timeout, cwd=cwd)

    def spawn_detached(
        self,
        script: str,
        *,
        env: Mapping[str, str | None] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        log_path: str | os.PathLike[str] | None = None,
    ) -> int:
        return proc.spawn_detached(script, env=env, cwd=cwd, log_path=log_path)

    # -- clock -----------------------------------------------------------

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, float(seconds)))

    def monotonic(self) -> float:
        return time.monotonic()

    # -- output ----------------------------------------------------------

    def emit(self, event: dict[str, Any]) -> None:
        """Emit one JSON line event on stdout."""

        sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def log_info(self, message: str) -> None:
        LOG.info(message)

    def log_warning(self, message: str) -> None:
        LOG.warning(message)

    def log_error(self, message: str) -> None:
        LOG.error(message)
