"""Test doubles: an in-process fake Runtime and a fake engine handler."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from moemem_trainer import net

Handler = Callable[[str, str, Any], net.HttpResponse]


def json_response(status: int, payload: Any) -> net.HttpResponse:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return net.HttpResponse(status=status, body=body)


class FakeRuntime:
    """Records HTTP/script calls instead of doing real I/O."""

    def __init__(self, handler: Handler | None = None) -> None:
        self.handler = handler
        self.calls: list[tuple[Any, ...]] = []
        self.events: list[dict[str, Any]] = []
        self.logs: list[tuple[str, str]] = []
        self._now = 0.0

    def http_request(
        self,
        method: str,
        url: str,
        payload: Any | None = None,
        *,
        api_key: str = "",
        timeout: float = 30.0,
    ) -> net.HttpResponse:
        self.calls.append(("http", method, url, payload))
        if self.handler is None:
            raise AssertionError(f"unexpected HTTP {method} {url}")
        return self.handler(method, url, payload)

    def run_script(
        self,
        script: str,
        *,
        env: Mapping[str, str | None] | None = None,
        timeout: float = 120.0,
        cwd: Any = None,
    ) -> None:
        self.calls.append(("script", script, None if env is None else dict(env)))

    def spawn_detached(
        self,
        script: str,
        *,
        env: Mapping[str, str | None] | None = None,
        cwd: Any = None,
        log_path: Any = None,
    ) -> int:
        self.calls.append(("detached", script, None if env is None else dict(env)))
        return 4242

    def sleep(self, seconds: float) -> None:
        self._now += float(seconds)

    def monotonic(self) -> float:
        self._now += 0.01
        return self._now

    def emit(self, event: dict[str, Any]) -> None:
        self.events.append(dict(event))

    def log_info(self, message: str) -> None:
        self.logs.append(("info", message))

    def log_warning(self, message: str) -> None:
        self.logs.append(("warning", message))

    def log_error(self, message: str) -> None:
        self.logs.append(("error", message))

    # -- helpers ---------------------------------------------------------

    def script_calls(self) -> list[tuple[Any, ...]]:
        return [c for c in self.calls if c[0] in ("script", "detached")]

    def http_calls(self, path_suffix: str | None = None) -> list[tuple[Any, ...]]:
        calls = [c for c in self.calls if c[0] == "http"]
        if path_suffix is None:
            return calls
        return [c for c in calls if c[2].endswith(path_suffix)]

    def events_of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("type") == event_type]


class FakeEngine:
    """Fake Strata/engine HTTP API that writes capture files on flush."""

    MEMORY_BASE_TOKENS = 4
    MEMORY_TEACHER_TOKENS = 5
    GENERIC_TOKENS = 3

    def __init__(
        self,
        *,
        layers: tuple[int, ...] = (0, 1, 2, 3),
        rank: int = 8,
        hidden: int = 64,
        enabled: bool = True,
        status_override: net.HttpResponse | None = None,
        digest_content: str | None = None,
        reload_response: net.HttpResponse | None = None,
        capture: bool = True,
        memory_samples: int = 1,
        answer_content: str | None = None,
        empty_capture: bool = False,
    ) -> None:
        self.layers = tuple(layers)
        self.rank = rank
        self.hidden = hidden
        self.enabled = enabled
        self.status_override = status_override
        self.memory_samples = int(memory_samples)
        self.digest_content = digest_content or json.dumps(
            {"items": [], "notes": ""}, ensure_ascii=False
        )
        self.reload_response = reload_response
        self.capture = capture
        self.answer_content = answer_content
        self.empty_capture = empty_capture
        self.flush_count = 0
        self.clear_count = 0
        self._flush_arrays: dict[int, np.ndarray] = {}

    def __call__(self, method: str, url: str, payload: Any) -> net.HttpResponse:
        if url.endswith("/health"):
            return json_response(200, {"status": "ok"})
        if url.endswith("/v1/memory/status"):
            if self.status_override is not None:
                return self.status_override
            return json_response(
                200,
                {
                    "enabled": self.enabled,
                    "version": "v0",
                    "layers": ",".join(str(x) for x in self.layers),
                    "layer_list": list(self.layers),
                    "rank": self.rank,
                    "hidden": self.hidden,
                    "bytes": 0,
                    "capture": self.capture,
                    "loaded": False,
                },
            )
        if url.endswith("/v1/chat/completions"):
            assert isinstance(payload, Mapping)
            if payload.get("max_tokens") == 1:
                content = "ok"
            elif payload.get("max_tokens") == 2048:
                content = self.digest_content
            elif self.answer_content is not None:
                content = self.answer_content
            elif payload.get("max_tokens") == 64 or payload.get("reasoning_effort") == "off":
                messages = payload.get("messages") or []
                has_system = any(
                    isinstance(m, Mapping) and m.get("role") == "system"
                    for m in messages
                )
                content = "这是关于记忆的准确回答" if has_system else "这是通用回答"
            else:
                content = self.digest_content
            return json_response(
                200,
                {"choices": [{"message": {"role": "assistant", "content": content}}]},
            )
        if url.endswith("/v1/memory/capture/clear"):
            self.clear_count += 1
            return json_response(200, {"ok": True})
        if url.endswith("/v1/memory/capture"):
            assert isinstance(payload, Mapping)
            self.capture = bool(payload.get("on"))
            return json_response(200, {"ok": True, "on": self.capture})
        if url.endswith("/v1/memory/capture/flush"):
            assert isinstance(payload, Mapping)
            directory = Path(str(payload["dir"]))
            self.flush_count += 1
            seq = self.flush_count
            if self.empty_capture:
                array = np.zeros(
                    (0, len(self.layers), self.hidden), dtype=np.float32
                )
            else:
                array = self._array_for(seq, directory.name)
            directory.mkdir(parents=True, exist_ok=True)
            files = []
            for pos, layer in enumerate(self.layers):
                name = f"cap_{layer}.f32"
                array[:, pos, :].astype("<f4").tofile(directory / name)
                files.append(name)
            meta = {
                "layers": list(self.layers),
                "hidden": self.hidden,
                "tokens": int(array.shape[0]),
                "files": files,
                "captured": True,
            }
            (directory / "capture.json").write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8"
            )
            return json_response(
                200,
                {
                    "ok": True,
                    "layers": list(self.layers),
                    "hidden": self.hidden,
                    "tokens": int(array.shape[0]),
                    "files": files,
                },
            )
        if url.endswith("/v1/memory/reload"):
            if self.reload_response is not None:
                return self.reload_response
            return json_response(
                200, {"ok": True, "version": "v1", "bytes": 123, "ms": 1}
            )
        raise AssertionError(f"unexpected URL {method} {url}")

    # Deterministic low-rank-ish data so memory samples differ from base.
    def _array_for(self, seq: int, name: str) -> np.ndarray:
        """Return ``[K, L, hidden]`` activations for one flush call.

        ``seq`` counts flush calls in order: for each memory sample one teacher
        flush then one base flush; generic samples only have a base flush.
        The last row models the engine's single generated decode token.
        """
        memory_flushes = 2 * self.memory_samples
        is_teacher = name.endswith("_teacher")
        if seq <= memory_flushes:
            sample = (seq - 1) // 2
            rng = np.random.default_rng(1000 + sample)
            num_layers = len(self.layers)
            base = rng.normal(
                0.0, 0.5, size=(self.MEMORY_BASE_TOKENS, num_layers, self.hidden)
            ).astype(np.float32)
            if not is_teacher:
                return base
            teacher = np.empty(
                (self.MEMORY_TEACHER_TOKENS, num_layers, self.hidden),
                dtype=np.float32,
            )
            # Extra leading prompt token (the teacher system prompt); the
            # trailing rows share the base prompt tail plus a memory delta.
            teacher[0] = rng.normal(
                0.0, 0.5, size=(num_layers, self.hidden)
            ).astype(np.float32)
            delta = np.zeros_like(base)
            for pos in range(num_layers):
                a = rng.normal(0.0, 0.15, size=(self.rank, self.hidden))
                b = rng.normal(0.0, 0.15, size=(self.hidden, self.rank))
                delta[:, pos, :] = (base[:, pos, :] @ a.T) @ b.T
            teacher[1:] = base + delta
            return teacher
        sample = seq - memory_flushes - 1
        rng = np.random.default_rng(5000 + sample)
        return rng.normal(
            1.0,
            0.2,
            size=(self.GENERIC_TOKENS, len(self.layers), self.hidden),
        ).astype(np.float32)
