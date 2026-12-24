"""End-to-end pipeline tests with a fake runtime (no network, no subprocess)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from moemem_trainer import net
from moemem_trainer import pipeline as pipeline_mod
from moemem_trainer.cancel import Cancellation
from moemem_trainer.capture import CAPTURE_ENV, NORMAL_ENV
from moemem_trainer.pipeline import Pipeline, parse_reload_response
from moemem_trainer.train import MemoryTrainer, state_path_for
from moemem_trainer.weights import load_memory_file, load_safetensors

from fakes import FakeEngine, FakeRuntime, json_response

LAYERS = (0, 1, 2, 3)
RANK = 8
HIDDEN = 64


def make_job(
    tmp_path: Path,
    *,
    mode: str = "train",
    epochs: int = 2,
    memories: int = 1,
    generic_prompts: list[str] | None = None,
    digest: dict | None = None,
    settings_extra: dict | None = None,
) -> dict:
    state_dir = tmp_path / "state"
    mem_list = [
        {
            "id": f"m{i}",
            "summary": f"记忆{i}",
            "detail": f"细节{i}",
            "category": "人物与关系",
            "queries": [f"关于记忆{i}的问题"],
            "pinned": False,
        }
        for i in range(memories)
    ]
    settings = {
        "generic_ratio": 0.2,
        "epochs": epochs,
        "learning_rate": 0.01,
        "max_generic_prompts": 4,
        "max_queries_per_memory": 3,
        "resume": False,
    }
    if settings_extra:
        settings.update(settings_extra)
    job = {
        "job_id": "job-test",
        "mode": mode,
        "state_dir": str(state_dir),
        "result": str(tmp_path / "result.json"),
        "cancel_file": str(tmp_path / "job.cancel"),
        "api_base": "http://127.0.0.1:8081",
        "api_key": "",
        "model": "test-model",
        "engine": {
            "config": "/tmp/config.json",
            "stop_script": "/tmp/stop.sh",
            "start_script": "/tmp/start.sh",
            "start_timeout_s": 5,
            "memory_layers": "0-3",
            "memory_rank": RANK,
            "base_model": "test-base",
        },
        "settings": settings,
        "train": {
            "memories": mem_list,
            "generic_prompts": generic_prompts if generic_prompts is not None else ["通用问题"],
            "output": str(tmp_path / "out" / "memory.safetensors"),
            "checkpoint": str(tmp_path / "out" / "checkpoint.safetensors"),
        },
    }
    if digest is not None:
        job["digest"] = digest
    return job


def make_runtime(tmp_path: Path, engine: FakeEngine) -> tuple[FakeRuntime, Cancellation]:
    rt = FakeRuntime(engine)
    cancel = Cancellation(tmp_path / "job.cancel", install_signals=False)
    return rt, cancel


def read_result(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))


def test_pipeline_train_mock(tmp_path) -> None:
    engine = FakeEngine(
        layers=LAYERS, rank=RANK, hidden=HIDDEN, memory_samples=1
    )
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=2)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 0

    # Strata sequence: stop → start(capture) → ... → stop → start(normal).
    scripts = rt.script_calls()
    assert [c[1] for c in scripts] == [
        "/tmp/stop.sh",
        "/tmp/start.sh",
        "/tmp/stop.sh",
        "/tmp/start.sh",
    ]
    assert scripts[0][2] is None
    assert scripts[1][2] == CAPTURE_ENV
    assert scripts[2][2] is None
    assert scripts[3][2] == NORMAL_ENV
    assert scripts[1][0] == "script" and scripts[3][0] == "script"

    # HTTP sequence: health(capture), status, chats/flushes, health(normal), reload.
    health_calls = rt.http_calls("/health")
    assert len(health_calls) >= 2
    status_calls = rt.http_calls("/v1/memory/status")
    assert len(status_calls) == 1
    flush_calls = rt.http_calls("/v1/memory/capture/flush")
    # 1 memory query (base + teacher) + 1 generic prompt (base only) = 3 flushes
    assert len(flush_calls) == 3
    chat_calls = rt.http_calls("/v1/chat/completions")
    capture_chats = [c for c in chat_calls if c[3].get("max_tokens") == 1]
    generate_chats = [c for c in chat_calls if c[3].get("max_tokens") == 64]
    assert len(capture_chats) == 3
    assert len(generate_chats) == 2
    assert all(c[3]["temperature"] == 0 for c in chat_calls)
    assert all(c[3].get("reasoning_effort") == "off" for c in generate_chats)
    # clear before teacher capture, base capture and generic capture.
    assert len(rt.http_calls("/v1/memory/capture/clear")) == 3
    toggle_calls = rt.http_calls("/v1/memory/capture")
    assert [c[3] for c in toggle_calls] == [{"on": True}, {"on": False}]
    reload_calls = rt.http_calls("/v1/memory/reload")
    assert len(reload_calls) == 1
    assert reload_calls[0][1] == "POST"
    output = tmp_path / "out" / "memory.safetensors"
    assert reload_calls[0][3] == {"path": str(output.resolve())}

    # Progress events cover all phases and the result event is last.
    phases = [e.get("phase") for e in rt.events if e.get("type") == "progress"]
    assert phases[0] == "capture"
    assert "train" in phases and "restart" in phases and "reload" in phases
    assert all(0.0 <= e["progress"] <= 1.0 for e in rt.events if e["type"] == "progress")
    result_events = rt.events_of_type("result")
    assert len(result_events) == 1
    assert result_events[0]["ok"] is True
    assert result_events[0]["type"] == "result"

    # Dataset saved next to the capture directories.
    dataset_path = tmp_path / "state" / "capture" / "job-test" / "dataset.npz"
    assert dataset_path.exists()
    with np.load(dataset_path) as data:
        # memory: K_b=4, K_t=5, decode row dropped -> 3 aligned tokens;
        # generic: K=3, decode row dropped -> 2 tokens.
        assert data["base"].shape == (5, len(LAYERS), HIDDEN)
        assert data["teacher"].shape == (5, len(LAYERS), HIDDEN)
        assert data["kinds"].tolist() == ["memory"] * 3 + ["generic"] * 2
        assert data["memory_ids"].tolist() == ["m0"] * 3 + [""] * 2
        np.testing.assert_array_equal(
            data["sample_weights"], np.ones(5, dtype=np.float32)
        )
        assert data["base"].dtype == np.float32

    # Output weights + metadata.
    mf = load_memory_file(output)
    assert mf.version == "v1"
    assert mf.layers == LAYERS
    assert mf.rank == RANK
    assert mf.hidden == HIDDEN
    assert mf.base_model == "test-base"
    assert mf.metadata["activation"] == "silu"
    assert mf.epoch == 2
    assert mf.metrics["epochs"] == 2
    assert set(mf.metrics) >= {
        "loss",
        "memory_gate_mean",
        "generic_gate_mean",
        "gate_separation",
        "cosine_sim",
        "epochs",
    }

    result = read_result(tmp_path)
    assert result["ok"] is True
    assert result["mode"] == "train"
    assert result["job_id"] == "job-test"
    assert result["output"] == str(output.resolve())
    assert result["version"] == "v1"
    assert result["bytes"] == output.stat().st_size
    assert result["layers"] == "0-3"
    assert result["rank"] == RANK
    assert result["trained_memory_ids"] == ["m0"]
    assert result["reloaded"] is True
    assert result["metrics"]["epochs"] == 2
    assert "loss" in result["metrics"]
    assert result["elapsed_s"] >= 0


def test_pipeline_full_mode_mock(tmp_path) -> None:
    digest_items = {
        "items": [
            {
                "action": "add",
                "summary": "用户叫小明",
                "detail": "小明",
                "category": "人物与关系",
                "queries": ["我叫什么"],
            }
        ],
        "notes": "",
    }
    engine = FakeEngine(
        layers=LAYERS,
        rank=RANK,
        hidden=HIDDEN,
        memory_samples=1,
        digest_content=json.dumps(digest_items, ensure_ascii=False),
    )
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(
        tmp_path,
        mode="full",
        epochs=1,
        digest={
            "turns": [{"role": "user", "content": "我叫小明"}],
            "existing_memories": [],
        },
    )
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 0
    result = read_result(tmp_path)
    assert result["ok"] is True
    assert result["mode"] == "full"
    assert result["digest"]["items"][0]["summary"] == "用户叫小明"
    assert result["train"]["ok"] is True
    assert result["train"]["output"] == result["output"]
    assert result["train"]["reloaded"] is True
    assert result["reloaded"] is True

    chat_calls = rt.http_calls("/v1/chat/completions")
    digest_calls = [c for c in chat_calls if c[3].get("max_tokens") == 2048]
    capture_calls = [c for c in chat_calls if c[3].get("max_tokens") == 1]
    generate_calls = [c for c in chat_calls if c[3].get("max_tokens") == 64]
    assert len(digest_calls) == 1
    assert digest_calls[0][3]["temperature"] == 0.2
    assert len(capture_calls) == 3
    assert len(generate_calls) == 2
    assert result["train"]["trained_memory_ids"] == ["m0"]
    assert result["trained_memory_ids"] == ["m0"]
    # Digest happens before Strata is stopped.
    first_script_index = next(i for i, c in enumerate(rt.calls) if c[0] == "script")
    first_digest_index = next(
        i
        for i, c in enumerate(rt.calls)
        if c[0] == "http" and c[2].endswith("/v1/chat/completions") and c[3].get("max_tokens") == 2048
    )
    assert first_digest_index < first_script_index


def test_pipeline_digest_only_mode(tmp_path) -> None:
    engine = FakeEngine(digest_content='{"items": [], "notes": "空"}')
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(
        tmp_path,
        mode="digest",
        digest={"turns": [{"role": "user", "content": "hi"}], "existing_memories": []},
    )
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 0
    result = read_result(tmp_path)
    assert result["ok"] is True
    assert result["mode"] == "digest"
    assert result["digest"] == {"items": [], "notes": "空"}
    assert rt.script_calls() == []


def test_pipeline_error_restarts_strata(tmp_path) -> None:
    engine = FakeEngine(
        layers=LAYERS,
        rank=RANK,
        hidden=HIDDEN,
        status_override=json_response(404, {"error": "not found"}),
    )
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 1
    result = read_result(tmp_path)
    assert result["ok"] is False
    assert result["mode"] == "train"
    assert "not enabled" in result["error"]

    # stop → start(capture) → stop capture instance → start(normal) restore
    scripts = rt.script_calls()
    assert [c[1] for c in scripts] == [
        "/tmp/stop.sh",
        "/tmp/start.sh",
        "/tmp/stop.sh",
        "/tmp/start.sh",
    ]
    assert scripts[1][2] == CAPTURE_ENV
    assert scripts[2][2] is None
    assert scripts[3][2] == NORMAL_ENV
    assert scripts[3][0] == "script"
    assert rt.http_calls("/v1/memory/reload") == []
    assert not (tmp_path / "out" / "memory.safetensors").exists()
    result_events = rt.events_of_type("result")
    assert len(result_events) == 1
    assert result_events[0]["ok"] is False


def test_pipeline_capture_failure_restarts_strata(tmp_path) -> None:
    engine = FakeEngine(layers=LAYERS, rank=RANK, hidden=HIDDEN)
    base_handler = engine

    def handler(method, url, payload):
        if url.endswith("/v1/chat/completions") and isinstance(payload, dict) and payload.get("max_tokens") == 1:
            return json_response(500, {"error": "capture chat failed"})
        return base_handler(method, url, payload)

    rt = FakeRuntime(handler)
    cancel = Cancellation(tmp_path / "job.cancel", install_signals=False)
    job = make_job(tmp_path, mode="train", epochs=1)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 1
    result = read_result(tmp_path)
    assert result["ok"] is False
    assert "capture chat failed" in result["error"]
    scripts = rt.script_calls()
    assert [c[1] for c in scripts] == [
        "/tmp/stop.sh",
        "/tmp/start.sh",
        "/tmp/stop.sh",
        "/tmp/start.sh",
    ]
    assert scripts[-1][2] == NORMAL_ENV
    # Capture is disabled even though the capture flow failed.
    toggles = rt.http_calls("/v1/memory/capture")
    assert [c[3] for c in toggles] == [{"on": True}, {"on": False}]


def test_pipeline_enables_capture_for_normal_engine_start(tmp_path) -> None:
    # Engine starts without STRATA_MOEMEM_CAPTURE (status.capture=false) and
    # the trainer turns capture on through the runtime endpoint.
    engine = FakeEngine(
        layers=LAYERS,
        rank=RANK,
        hidden=HIDDEN,
        memory_samples=1,
        capture=False,
    )
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 0
    assert read_result(tmp_path)["ok"] is True
    toggles = rt.http_calls("/v1/memory/capture")
    assert [c[3] for c in toggles] == [{"on": True}, {"on": False}]
    assert engine.capture is False


def test_pipeline_tolerates_missing_capture_toggle_endpoint(tmp_path) -> None:
    engine = FakeEngine(layers=LAYERS, rank=RANK, hidden=HIDDEN, memory_samples=1)

    def handler(method, url, payload):
        if url.endswith("/v1/memory/capture"):
            return json_response(404, {"error": "not found"})
        return engine(method, url, payload)

    rt = FakeRuntime(handler)
    cancel = Cancellation(tmp_path / "job.cancel", install_signals=False)
    job = make_job(tmp_path, mode="train", epochs=1)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 0
    toggles = rt.http_calls("/v1/memory/capture")
    assert [c[3] for c in toggles] == [{"on": True}, {"on": False}]


def test_pipeline_cancel_during_training(tmp_path, monkeypatch) -> None:
    engine = FakeEngine(layers=LAYERS, rank=RANK, hidden=HIDDEN, memory_samples=1)
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=5)
    cancel_file = tmp_path / "job.cancel"

    class CancellingTrainer(MemoryTrainer):
        def train(self, **kwargs):
            original_cb = kwargs.get("progress_callback")

            def cb(progress):
                if original_cb is not None:
                    original_cb(progress)
                if progress.epoch == 1:
                    cancel_file.write_text("cancel", encoding="utf-8")

            kwargs["progress_callback"] = cb
            return super().train(**kwargs)

    monkeypatch.setattr(pipeline_mod, "MemoryTrainer", CancellingTrainer)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 130
    result = read_result(tmp_path)
    assert result["ok"] is False
    assert result["cancelled"] is True
    assert result["mode"] == "train"
    checkpoint = tmp_path / "out" / "checkpoint.safetensors"
    assert result["checkpoint"] == str(checkpoint)
    assert result["epoch"] == 1
    assert checkpoint.exists()
    state = json.loads(state_path_for(checkpoint).read_text(encoding="utf-8"))
    assert state["epoch"] == 1
    assert state["partial"] is True
    assert not (tmp_path / "out" / "memory.safetensors").exists()

    # On cancel Strata is restored detached (fast path).
    detached = [c for c in rt.calls if c[0] == "detached"]
    assert len(detached) == 1
    assert detached[0][1] == "/tmp/start.sh"
    assert detached[0][2] == NORMAL_ENV
    # No reload call on cancel.
    assert rt.http_calls("/v1/memory/reload") == []
    result_events = rt.events_of_type("result")
    assert len(result_events) == 1
    assert result_events[0]["cancelled"] is True


def test_pipeline_reload_failure_is_nonfatal(tmp_path) -> None:
    engine = FakeEngine(
        layers=LAYERS,
        rank=RANK,
        hidden=HIDDEN,
        memory_samples=1,
        reload_response=json_response(500, {"error": "reload failed"}),
    )
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 0
    result = read_result(tmp_path)
    assert result["ok"] is True
    assert result["reloaded"] is False
    assert "reload failed" in result["reload_error"]
    # Retried up to 3 times.
    assert len(rt.http_calls("/v1/memory/reload")) == 3
    assert (tmp_path / "out" / "memory.safetensors").exists()


def test_pipeline_memory_status_disabled(tmp_path) -> None:
    engine = FakeEngine(
        layers=LAYERS,
        rank=RANK,
        hidden=HIDDEN,
        status_override=json_response(200, {"enabled": False}),
    )
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 1
    result = read_result(tmp_path)
    assert result["ok"] is False
    assert "not enabled" in result["error"]
    scripts = rt.script_calls()
    assert scripts[-2][1] == "/tmp/stop.sh"
    assert scripts[-1][1] == "/tmp/start.sh"
    assert scripts[-1][2] == NORMAL_ENV


def test_parse_reload_response_variants() -> None:
    ok, err = parse_reload_response(json_response(200, {"ok": True}))
    assert ok is True and err is None
    ok, err = parse_reload_response(json_response(200, {}))
    assert ok is True and err is None
    ok, err = parse_reload_response(json_response(200, {"ok": False, "error": "bad file"}))
    assert ok is False and err == "bad file"
    ok, err = parse_reload_response(json_response(500, {"error": "boom"}))
    assert ok is False and "500" in err
    ok, err = parse_reload_response(net.HttpResponse(200, b""))
    assert ok is True and err is None


def test_pipeline_missing_memories_is_error(tmp_path) -> None:
    engine = FakeEngine(layers=LAYERS, rank=RANK, hidden=HIDDEN)
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1, memories=0)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 1
    result = read_result(tmp_path)
    assert result["ok"] is False
    assert "no trainable memories" in result["error"]
    assert rt.script_calls() == []


def test_pipeline_uses_passed_memories_including_pending(tmp_path) -> None:
    engine = FakeEngine(layers=LAYERS, rank=RANK, hidden=HIDDEN, memory_samples=2)
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1, memories=2)
    job["train"]["memories"][0]["status"] = "pending"
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 0
    # Plugin-side selection is authoritative: both memories are trained.
    # 2 memories * 2 flushes + 1 generic = 5 flushes.
    assert len(rt.http_calls("/v1/memory/capture/flush")) == 5
    result = read_result(tmp_path)
    assert result["trained_memory_ids"] == ["m0", "m1"]


def test_pipeline_pinned_memory_sample_weight(tmp_path) -> None:
    engine = FakeEngine(layers=LAYERS, rank=RANK, hidden=HIDDEN, memory_samples=1)
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1)
    job["train"]["memories"][0]["pinned"] = True
    job["train"]["memories"][0]["sample_weight"] = 1.5
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 0
    dataset_path = tmp_path / "state" / "capture" / "job-test" / "dataset.npz"
    with np.load(dataset_path) as data:
        np.testing.assert_array_equal(
            data["sample_weights"],
            np.asarray([1.5] * 3 + [1.0] * 2, dtype=np.float32),
        )


def test_pipeline_skips_empty_teacher_answers(tmp_path) -> None:
    engine = FakeEngine(
        layers=LAYERS,
        rank=RANK,
        hidden=HIDDEN,
        answer_content="",
    )
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 1
    result = read_result(tmp_path)
    assert result["ok"] is False
    assert "no usable capture samples" in result["error"] or "no memory answers" in result["error"]
    # No capture chat / flush should happen for skipped answers.
    assert rt.http_calls("/v1/memory/capture/flush") == []
    assert rt.http_calls("/v1/memory/reload") == []


def test_pipeline_tolerates_empty_cache_capture(tmp_path) -> None:
    engine = FakeEngine(
        layers=LAYERS,
        rank=RANK,
        hidden=HIDDEN,
        empty_capture=True,
    )
    rt, cancel = make_runtime(tmp_path, engine)
    job = make_job(tmp_path, mode="train", epochs=1)
    code = Pipeline(job, runtime=rt, cancel_token=cancel, install_signals=False).run()
    assert code == 1
    result = read_result(tmp_path)
    assert result["ok"] is False
    assert "no usable capture samples" in result["error"]
    # The pipeline still restored Strata after the capture failure.
    assert rt.script_calls()[-1][2] == NORMAL_ENV
