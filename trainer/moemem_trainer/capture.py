"""Capture-stage helpers: engine status, Strata lifecycle, capture flush.

The :class:`StrataLifecycle` helper guarantees that whenever this process
stopped Strata it attempts to start it again — synchronously on failures, or
detached (fast) on cancellation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import net
from .errors import CancelledError, CaptureError, MemoryNotEnabledError, PipelineError
from .proc import ScriptError
from .runtime import Runtime
from .weights import parse_layers

CAPTURE_ENV: dict[str, str | None] = {
    "STRATA_MOEMEM_CAPTURE": "1",
    "STRATA_MOEMEM_DISABLE": "1",
}
# None means "remove this variable from the inherited environment".
NORMAL_ENV: dict[str, str | None] = {
    "STRATA_MOEMEM_CAPTURE": None,
    "STRATA_MOEMEM_DISABLE": None,
}
DEFAULT_STOP_TIMEOUT_S = 120.0
DEFAULT_HEALTH_POLL_S = 0.5

NOT_ENABLED_HINT = (
    "engine memory expert is not enabled. Deploy the engine memory-expert patch "
    "and start Strata with --memory-expert/--memory-layers/--memory-rank "
    "(see docs/CONTRACT.md sections 2.1 and 2.4), then retry the job."
)


def api_url(api_base: str, path: str) -> str:
    """Join an API base and an absolute path."""

    return net.url_join(api_base, path)


@dataclass
class EngineStatus:
    """Parsed ``GET /v1/memory/status`` payload."""

    enabled: bool
    version: str = ""
    layers: tuple[int, ...] = ()
    rank: int = 0
    hidden: int = 0
    bytes: int = 0
    capture: bool = False
    loaded: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaptureData:
    """Capture buffers for one request."""

    layers: tuple[int, ...]
    hidden: int
    array: np.ndarray  # [L, hidden] float32
    files: list[str]
    directory: str


# ---------------------------------------------------------------------------
# HTTP operations
# ---------------------------------------------------------------------------


def wait_for_health(
    runtime: Runtime,
    api_base: str,
    *,
    timeout_s: float = 600.0,
    cancel_check: Callable[[], bool] | None = None,
    poll_interval: float = DEFAULT_HEALTH_POLL_S,
    api_key: str = "",
    request_timeout: float = 5.0,
) -> None:
    """Poll ``GET /health`` until 2xx or timeout."""

    url = api_url(api_base, "/health")
    deadline = runtime.monotonic() + max(0.0, float(timeout_s))
    last_error = "no response"
    while True:
        if cancel_check is not None and cancel_check():
            raise CancelledError("cancelled while waiting for Strata /health")
        try:
            resp = runtime.http_request(
                "GET", url, api_key=api_key, timeout=request_timeout
            )
            if resp.ok:
                return
            last_error = f"HTTP {resp.status}: {resp.error_message()}"
        except net.HttpConnectionError as exc:
            last_error = str(exc)
        now = runtime.monotonic()
        if now >= deadline:
            break
        runtime.sleep(min(max(0.01, poll_interval), max(0.01, deadline - now)))
    raise PipelineError(
        f"Strata /health at {url} did not become ready within {timeout_s:g}s "
        f"(last: {last_error})"
    )


def fetch_engine_status(runtime: Runtime, api_base: str, api_key: str = "") -> EngineStatus:
    """Query ``/v1/memory/status`` and raise a clear error when disabled."""

    url = api_url(api_base, "/v1/memory/status")
    try:
        resp = runtime.http_request("GET", url, api_key=api_key, timeout=15.0)
    except net.HttpConnectionError as exc:
        raise CaptureError(f"cannot query engine memory status: {exc}") from exc
    msg = resp.error_message()
    lower = msg.lower()
    if (
        resp.status in (404, 405)
        or "memory expert not enabled" in lower
        or (resp.status == 503 and "not enabled" in lower)
    ):
        raise MemoryNotEnabledError(
            f"GET /v1/memory/status -> HTTP {resp.status}: {msg}. {NOT_ENABLED_HINT}"
        )
    if not resp.ok:
        raise CaptureError(
            f"GET /v1/memory/status failed: HTTP {resp.status}: {msg}"
        )
    data = resp.json()
    if not isinstance(data, dict):
        raise CaptureError("GET /v1/memory/status did not return a JSON object")
    enabled = bool(data.get("enabled"))
    if not enabled:
        raise MemoryNotEnabledError(
            f"GET /v1/memory/status reports enabled=false. {NOT_ENABLED_HINT}"
        )
    layer_list = data.get("layer_list")
    try:
        if isinstance(layer_list, list) and layer_list:
            layers = tuple(int(x) for x in layer_list)
        elif data.get("layers"):
            layers = parse_layers(data["layers"])
        else:
            layers = ()
    except Exception as exc:
        raise CaptureError(f"invalid layer list in engine status: {exc}") from exc
    try:
        rank = int(data.get("rank") or 0)
        hidden = int(data.get("hidden") or 0)
        byte_count = int(data.get("bytes") or 0)
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"invalid numeric fields in engine status: {exc}") from exc
    return EngineStatus(
        enabled=enabled,
        version=str(data.get("version") or ""),
        layers=layers,
        rank=rank,
        hidden=hidden,
        bytes=byte_count,
        capture=bool(data.get("capture", False)),
        loaded=bool(data.get("loaded", False)),
        raw=dict(data),
    )


def chat_once(
    runtime: Runtime,
    api_base: str,
    api_key: str,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Send one capture chat completion (``max_tokens=1, temperature=0``)."""

    payload = {
        "model": model,
        "messages": list(messages),
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
    }
    url = api_url(api_base, "/v1/chat/completions")
    try:
        resp = runtime.http_request("POST", url, payload, api_key=api_key, timeout=timeout)
    except net.HttpConnectionError as exc:
        raise CaptureError(f"chat completion request failed: {exc}") from exc
    if not resp.ok:
        raise CaptureError(
            f"chat completion failed: HTTP {resp.status}: {resp.error_message()}"
        )
    data = resp.json()
    if not isinstance(data, dict) or "choices" not in data:
        raise CaptureError("chat completion response is missing 'choices'")
    return data


def read_capture_dir(directory: str | Path) -> CaptureData:
    """Read ``capture.json`` and ``cap_<L>.f32`` from a capture directory."""

    cap_dir = Path(directory)
    meta_path = cap_dir / "capture.json"
    if not meta_path.is_file():
        raise CaptureError(f"capture.json not found in {cap_dir}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CaptureError(f"cannot read {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise CaptureError(f"{meta_path} does not contain a JSON object")
    if meta.get("captured") is False:
        raise CaptureError(f"capture buffer in {cap_dir} is empty (captured=false)")
    layers_raw = meta.get("layers")
    if not layers_raw:
        raise CaptureError(f"{meta_path} is missing 'layers'")
    try:
        if isinstance(layers_raw, str):
            layers = parse_layers(layers_raw)
        else:
            layers = tuple(int(x) for x in layers_raw)
        hidden = int(meta.get("hidden"))
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"invalid layers/hidden in {meta_path}: {exc}") from exc
    if hidden <= 0:
        raise CaptureError(f"invalid hidden={hidden} in {meta_path}")
    files = meta.get("files")
    if not isinstance(files, list) or not files:
        files = [f"cap_{layer}.f32" for layer in layers]
    rows: list[np.ndarray] = []
    expected_bytes = hidden * 4
    for layer in layers:
        path = cap_dir / f"cap_{layer}.f32"
        if not path.is_file():
            raise CaptureError(f"capture file {path} is missing")
        raw = path.read_bytes()
        if len(raw) != expected_bytes:
            raise CaptureError(
                f"capture file {path} has {len(raw)} bytes, expected "
                f"{expected_bytes} (hidden={hidden})"
            )
        rows.append(np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True))
    array = np.stack(rows, axis=0).astype(np.float32)
    return CaptureData(
        layers=layers,
        hidden=hidden,
        array=array,
        files=[str(x) for x in files],
        directory=str(cap_dir),
    )


def flush_capture(
    runtime: Runtime,
    api_base: str,
    api_key: str,
    directory: str | Path,
) -> CaptureData:
    """Ask the engine to flush capture buffers and read the resulting files."""

    payload = {"dir": str(Path(directory))}
    url = api_url(api_base, "/v1/memory/capture/flush")
    try:
        resp = runtime.http_request("POST", url, payload, api_key=api_key, timeout=60.0)
    except net.HttpConnectionError as exc:
        raise CaptureError(f"memory capture flush failed: {exc}") from exc
    if not resp.ok:
        raise CaptureError(
            f"memory capture flush failed: HTTP {resp.status}: {resp.error_message()}"
        )
    data = resp.json()
    if not isinstance(data, dict):
        raise CaptureError("memory capture flush response is not a JSON object")
    if data.get("ok") is not True:
        raise CaptureError(
            f"memory capture flush rejected: {data.get('error') or resp.error_message()}"
        )
    cap = read_capture_dir(directory)
    if data.get("hidden") is not None and int(data["hidden"]) != cap.hidden:
        raise CaptureError(
            f"flush response hidden={data['hidden']} does not match capture.json hidden={cap.hidden}"
        )
    if data.get("layers") is not None:
        try:
            resp_layers = tuple(int(x) for x in data["layers"])
        except (TypeError, ValueError) as exc:
            raise CaptureError(f"invalid layers in flush response: {exc}") from exc
        if resp_layers != cap.layers:
            raise CaptureError(
                f"flush response layers {resp_layers} do not match capture.json layers {cap.layers}"
            )
    return cap


@dataclass
class CaptureClient:
    """Capture-mode HTTP client (chat + flush + status)."""

    runtime: Runtime
    api_base: str
    api_key: str
    model: str

    def status(self) -> EngineStatus:
        return fetch_engine_status(self.runtime, self.api_base, self.api_key)

    def chat(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return chat_once(
            self.runtime, self.api_base, self.api_key, self.model, messages
        )

    def flush(self, directory: str | Path) -> CaptureData:
        return flush_capture(self.runtime, self.api_base, self.api_key, directory)


# ---------------------------------------------------------------------------
# Strata lifecycle
# ---------------------------------------------------------------------------


class StrataLifecycle:
    """Track Strata stop/start state and guarantee restoration attempts."""

    def __init__(
        self,
        runtime: Runtime,
        *,
        stop_script: str,
        start_script: str,
        api_base: str,
        api_key: str = "",
        start_timeout_s: float = 600.0,
        stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
        health_poll_s: float = DEFAULT_HEALTH_POLL_S,
        cancel_check: Callable[[], bool] | None = None,
        log_dir: str | Path | None = None,
    ) -> None:
        self.runtime = runtime
        self.stop_script = stop_script
        self.start_script = start_script
        self.api_base = api_base
        self.api_key = api_key
        self.start_timeout_s = float(start_timeout_s)
        self.stop_timeout_s = float(stop_timeout_s)
        self.health_poll_s = float(health_poll_s)
        self.cancel_check = cancel_check
        self.log_dir = Path(log_dir) if log_dir is not None else None
        # True while this process is responsible for Strata being down.
        self.stopped = False
        # True while the running instance is the capture-mode instance.
        self.capture = False

    @property
    def needs_restore(self) -> bool:
        return self.stopped or self.capture

    def stop(self) -> None:
        """Run the stop script.  A script failure is logged but not fatal."""

        self.runtime.log_info(f"stopping Strata via {self.stop_script}")
        try:
            self.runtime.run_script(
                self.stop_script, env=None, timeout=self.stop_timeout_s
            )
        except ScriptError as exc:
            self.runtime.log_warning(
                f"stop script reported a problem (continuing): {exc}"
            )
        self.stopped = True
        self.capture = False

    def start_capture(self) -> None:
        """Start Strata with capture enabled and wait until healthy."""

        self.runtime.log_info("starting Strata in capture mode")
        self.runtime.run_script(
            self.start_script,
            env=dict(CAPTURE_ENV),
            timeout=self.start_timeout_s,
        )
        self.stopped = False
        self.capture = True
        wait_for_health(
            self.runtime,
            self.api_base,
            timeout_s=self.start_timeout_s,
            cancel_check=self.cancel_check,
            poll_interval=self.health_poll_s,
            api_key=self.api_key,
        )

    def start_normal(self, *, wait: bool = True) -> None:
        """Start Strata in normal (non-capture) mode."""

        self.runtime.log_info("starting Strata in normal mode")
        self.runtime.run_script(
            self.start_script,
            env=dict(NORMAL_ENV),
            timeout=self.start_timeout_s,
        )
        self.stopped = False
        self.capture = False
        if wait:
            wait_for_health(
                self.runtime,
                self.api_base,
                timeout_s=self.start_timeout_s,
                cancel_check=self.cancel_check,
                poll_interval=self.health_poll_s,
                api_key=self.api_key,
            )

    def restore_detached(self) -> None:
        """Spawn the normal start script detached (fast cancel path)."""

        log_path = None
        if self.log_dir is not None:
            log_path = str(self.log_dir / "strata-restore.log")
        self.runtime.log_info("restoring Strata (detached start)")
        self.runtime.spawn_detached(
            self.start_script, env=dict(NORMAL_ENV), log_path=log_path
        )
        self.stopped = False
        self.capture = False

    def restore(self, *, wait: bool = True) -> bool:
        """Restore Strata if this process stopped it; return success."""

        if not self.needs_restore:
            return True
        # A running capture-mode instance is not a normal serving instance:
        # stop it first so the start script starts from a clean state.
        if self.capture and not self.stopped:
            try:
                self.stop()
            except Exception as exc:
                self.runtime.log_warning(f"stop before restore failed: {exc}")
        try:
            self.start_normal(wait=wait)
            return True
        except Exception as exc:
            self.runtime.log_error(f"failed to restore Strata normally: {exc}")
            if not self.needs_restore:
                # The start script ran but the health check did not pass; do
                # not spawn a second start script on top of it.
                return False
            try:
                self.restore_detached()
                return True
            except Exception as exc2:
                self.runtime.log_error(
                    f"failed to spawn detached Strata start: {exc2}"
                )
                return False
