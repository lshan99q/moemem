"""Capture helpers and Strata lifecycle tests (no real engine/network)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from moemem_trainer import net
from moemem_trainer.capture import (
    CAPTURE_ENV,
    NORMAL_ENV,
    CaptureClient,
    StrataLifecycle,
    aligned_tail,
    fetch_engine_status,
    flush_capture,
    read_capture_dir,
    set_capture,
    wait_for_health,
)
from moemem_trainer.errors import (
    CancelledError,
    CaptureError,
    MemoryNotEnabledError,
    PipelineError,
)
from moemem_trainer.weights import parse_layers

from fakes import FakeRuntime, json_response


def _write_capture(
    directory: Path,
    layers=(1, 2),
    hidden=4,
    tokens=3,
    value=1.0,
    *,
    include_tokens=True,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for pos, layer in enumerate(layers):
        arr = np.empty((tokens, hidden), dtype="<f4")
        for k in range(tokens):
            arr[k] = value + pos + 0.25 * k
        arr.tofile(directory / f"cap_{layer}.f32")
        files.append(f"cap_{layer}.f32")
    meta = {
        "layers": list(layers),
        "hidden": hidden,
        "files": files,
        "captured": True,
    }
    if include_tokens:
        meta["tokens"] = int(tokens)
    (directory / "capture.json").write_text(json.dumps(meta), encoding="utf-8")


def test_fetch_engine_status_success() -> None:
    rt = FakeRuntime(
        lambda m, u, p: json_response(
            200,
            {
                "enabled": True,
                "version": "v1",
                "layers": "1-2",
                "rank": 4,
                "hidden": 8,
                "bytes": 10,
                "capture": True,
                "loaded": False,
            },
        )
    )
    status = fetch_engine_status(rt, "http://x")
    assert status.enabled is True
    assert status.layers == (1, 2)
    assert status.rank == 4
    assert status.hidden == 8
    assert status.capture is True
    assert status.raw["version"] == "v1"


def test_fetch_engine_status_not_enabled_errors() -> None:
    rt = FakeRuntime(lambda m, u, p: json_response(404, {"error": "not found"}))
    with pytest.raises(MemoryNotEnabledError, match="not enabled"):
        fetch_engine_status(rt, "http://x")

    rt = FakeRuntime(
        lambda m, u, p: json_response(200, {"enabled": False, "layers": "1-2"})
    )
    with pytest.raises(MemoryNotEnabledError, match="enabled=false"):
        fetch_engine_status(rt, "http://x")

    rt = FakeRuntime(lambda m, u, p: json_response(500, {"error": "boom"}))
    with pytest.raises(CaptureError, match="HTTP 500"):
        fetch_engine_status(rt, "http://x")


def test_read_capture_dir_and_flush(tmp_path) -> None:
    directory = tmp_path / "cap"
    _write_capture(directory, layers=(1, 2), hidden=4, value=2.0)
    cap = read_capture_dir(directory)
    assert cap.layers == (1, 2)
    assert cap.hidden == 4
    assert cap.tokens == 3
    assert cap.array.shape == (3, 2, 4)
    assert cap.array.dtype == np.float32
    np.testing.assert_array_equal(cap.array[0, 0], np.full(4, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(cap.array[1, 0], np.full(4, 2.25, dtype=np.float32))
    np.testing.assert_array_equal(cap.array[0, 1], np.full(4, 3.0, dtype=np.float32))

    # Missing file / wrong size are reported clearly.
    (directory / "cap_2.f32").write_bytes(b"\x00" * 3)
    with pytest.raises(CaptureError, match="expected"):
        read_capture_dir(directory)

    out_dir = tmp_path / "flush"
    rt = FakeRuntime(
        lambda m, u, p: (
            _write_capture(out_dir, layers=(1, 2), hidden=4, tokens=2, value=5.0)
            or json_response(
                200, {"ok": True, "layers": [1, 2], "hidden": 4, "tokens": 2}
            )
        )
    )
    cap = flush_capture(rt, "http://x", "", out_dir)
    assert cap.array[0, 0, 0] == pytest.approx(5.0)
    assert rt.calls[0][2] == "http://x/v1/memory/capture/flush"
    assert rt.calls[0][3] == {"dir": str(out_dir)}


def test_read_capture_dir_infers_tokens_without_metadata(tmp_path) -> None:
    directory = tmp_path / "v1"
    _write_capture(directory, tokens=2, include_tokens=False)
    cap = read_capture_dir(directory)
    assert cap.tokens == 2
    assert cap.array.shape == (2, 2, 4)


def test_read_capture_dir_allows_empty_cache_capture(tmp_path) -> None:
    directory = tmp_path / "empty"
    _write_capture(directory, tokens=0)
    cap = read_capture_dir(directory)
    assert cap.tokens == 0
    assert cap.array.shape == (0, 2, 4)


def test_aligned_tail_slices_and_drops_decode_row() -> None:
    base = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
    teacher = np.arange(100, 100 + 6 * 2 * 3, dtype=np.float32).reshape(6, 2, 3)

    b, t = aligned_tail(base, teacher, max_tokens=10)
    assert b.shape == (4, 2, 3) and t.shape == (4, 2, 3)
    np.testing.assert_array_equal(b, base[-4:])
    np.testing.assert_array_equal(t, teacher[-4:])

    b, t = aligned_tail(base, teacher, max_tokens=2)
    np.testing.assert_array_equal(b, base[-2:])
    np.testing.assert_array_equal(t, teacher[-2:])

    # drop_last removes the engine's generated decode row before aligning.
    b, t = aligned_tail(base, teacher, max_tokens=10, drop_last=True)
    assert b.shape == (3, 2, 3) and t.shape == (3, 2, 3)
    np.testing.assert_array_equal(b, base[:3])
    np.testing.assert_array_equal(t, teacher[2:5])

    # K == 1 is a single prompt row (no decode row was appended); keep it.
    b, t = aligned_tail(base[:1], teacher[:1], max_tokens=4, drop_last=True)
    assert b.shape == (1, 2, 3) and t.shape == (1, 2, 3)
    with pytest.raises(CaptureError):
        aligned_tail(base[:0], teacher[:0], max_tokens=4, drop_last=True)
    with pytest.raises(CaptureError):
        aligned_tail(base, teacher[:, :1], max_tokens=2)


def test_capture_client_clear_and_generate() -> None:
    def handler(method, url, payload):
        if url.endswith("/v1/memory/capture/clear"):
            return json_response(200, {"ok": True})
        return json_response(
            200,
            {"choices": [{"message": {"role": "assistant", "content": " 回答内容 "}}]},
        )

    rt = FakeRuntime(handler)
    client = CaptureClient(rt, "http://x", "key", "model")
    client.clear()
    answer = client.generate([{"role": "user", "content": "hi"}])
    assert answer == "回答内容"
    assert rt.calls[0][2] == "http://x/v1/memory/capture/clear"
    assert rt.calls[0][3] == {}
    assert rt.calls[1][2] == "http://x/v1/chat/completions"
    payload = rt.calls[1][3]
    assert payload["max_tokens"] == 64
    assert payload["temperature"] == 0.0
    assert payload["reasoning_effort"] == "off"

    rt_fail = FakeRuntime(lambda m, u, p: json_response(500, {"error": "boom"}))
    with pytest.raises(CaptureError, match="HTTP 500"):
        CaptureClient(rt_fail, "http://x", "", "m").clear()


def test_set_capture_posts_toggle_and_ignores_404() -> None:
    rt = FakeRuntime(lambda m, u, p: json_response(200, {"ok": True, "on": p["on"]}))
    set_capture(rt, "http://x", "key", True)
    set_capture(rt, "http://x", "key", False)
    assert rt.calls[0][1] == "POST"
    assert rt.calls[0][2] == "http://x/v1/memory/capture"
    assert rt.calls[0][3] == {"on": True}
    assert rt.calls[1][3] == {"on": False}

    # Older engines / memory-disabled engines may not expose the endpoint.
    rt_404 = FakeRuntime(lambda m, u, p: json_response(404, {"error": "not found"}))
    set_capture(rt_404, "http://x", "", True)

    rt_500 = FakeRuntime(lambda m, u, p: json_response(500, {"error": "boom"}))
    with pytest.raises(CaptureError, match="HTTP 500"):
        set_capture(rt_500, "http://x", "", True)

    rt_rejected = FakeRuntime(
        lambda m, u, p: json_response(200, {"ok": False, "error": "busy"})
    )
    with pytest.raises(CaptureError, match="busy"):
        set_capture(rt_rejected, "http://x", "", True)

    rt_client = FakeRuntime(lambda m, u, p: json_response(200, {"ok": True}))
    CaptureClient(rt_client, "http://x", "", "m").set_capture(True)
    assert rt_client.calls[0][3] == {"on": True}


def test_flush_rejects_not_ok_and_mismatch(tmp_path) -> None:
    directory = tmp_path / "cap"
    _write_capture(directory, layers=(1, 2), hidden=4)
    rt = FakeRuntime(lambda m, u, p: json_response(200, {"ok": False, "error": "no buffer"}))
    with pytest.raises(CaptureError, match="no buffer"):
        flush_capture(rt, "http://x", "", directory)
    rt = FakeRuntime(
        lambda m, u, p: json_response(200, {"ok": True, "layers": [1, 2], "hidden": 5})
    )
    with pytest.raises(CaptureError, match="hidden"):
        flush_capture(rt, "http://x", "", directory)
    rt = FakeRuntime(
        lambda m, u, p: json_response(
            200, {"ok": True, "layers": [1, 2], "hidden": 4, "tokens": 99}
        )
    )
    with pytest.raises(CaptureError, match="tokens"):
        flush_capture(rt, "http://x", "", directory)


def test_wait_for_health_timeout_and_cancel() -> None:
    rt = FakeRuntime(lambda m, u, p: json_response(503, {"error": "starting"}))
    with pytest.raises(PipelineError, match="did not become ready"):
        wait_for_health(rt, "http://x", timeout_s=1.0, poll_interval=0.2)
    assert len(rt.calls) >= 2

    calls = {"n": 0}

    def cancel_check() -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    rt = FakeRuntime(lambda m, u, p: json_response(503, {"error": "starting"}))
    with pytest.raises(CancelledError):
        wait_for_health(rt, "http://x", timeout_s=10.0, cancel_check=cancel_check)


def test_lifecycle_env_and_detached_restore(tmp_path) -> None:
    rt = FakeRuntime(lambda m, u, p: json_response(200, {"status": "ok"}))
    life = StrataLifecycle(
        rt,
        stop_script="stop.sh",
        start_script="start.sh",
        api_base="http://x",
        log_dir=tmp_path,
    )
    assert life.needs_restore is False
    life.stop()
    assert life.stopped is True
    assert life.needs_restore is True
    assert rt.script_calls()[-1] == ("script", "stop.sh", None)

    life.start_capture()
    assert life.capture is True
    assert life.stopped is False
    assert life.needs_restore is True
    script_calls = rt.script_calls()
    assert script_calls[-1][0] == "script"
    assert script_calls[-1][1] == "start.sh"
    assert script_calls[-1][2] == CAPTURE_ENV
    assert script_calls[-1][2]["STRATA_MOEMEM_CAPTURE"] == "1"
    assert script_calls[-1][2]["STRATA_MOEMEM_DISABLE"] == "1"
    assert rt.http_calls("/health")

    life.restore_detached()
    assert life.needs_restore is False
    detached = [c for c in rt.calls if c[0] == "detached"]
    assert len(detached) == 1
    assert detached[0][1] == "start.sh"
    assert detached[0][2] == NORMAL_ENV


def test_lifecycle_start_normal_and_restore_after_health_failure(tmp_path) -> None:
    state = {"healthy": True}

    def handler(m, u, p):
        if u.endswith("/health"):
            if state["healthy"]:
                return json_response(200, {"status": "ok"})
            return json_response(503, {"error": "down"})
        return json_response(200, {})

    rt = FakeRuntime(handler)
    life = StrataLifecycle(
        rt,
        stop_script="stop.sh",
        start_script="start.sh",
        api_base="http://x",
        start_timeout_s=0.5,
        health_poll_s=0.1,
    )
    life.stop()
    state["healthy"] = False
    with pytest.raises(PipelineError):
        life.start_capture()
    assert life.capture is True
    assert life.needs_restore is True

    # Health stays down: restore reports failure but still runs the normal script.
    ok = life.restore(wait=True)
    assert ok is False
    normal_starts = [
        c for c in rt.script_calls() if c[1] == "start.sh" and c[2] == NORMAL_ENV
    ]
    assert len(normal_starts) == 1
    assert life.needs_restore is False


def test_parse_layers_for_status() -> None:
    assert parse_layers("20-35")[0] == 20
    assert len(parse_layers("20-35")) == 16
    assert isinstance(net.HttpResponse(200).ok, bool)
