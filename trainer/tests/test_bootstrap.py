"""Tests for MoEMem v4.0 Bootstrap Prior (memory_v0_bootstrap) & replay mixing."""

from __future__ import annotations

import json
from pathlib import Path

from moemem_trainer import bootstrap, pipeline, weights
from fakes import FakeRuntime


def test_bootstrap_prior_dataset_covers_three_instincts_and_no_forbidden_terms() -> None:
    rows = bootstrap.load_bootstrap_prior()
    assert len(rows) >= 18
    errors = bootstrap.validate_bootstrap_rows(rows)
    assert errors == []

    instincts = {r["instinct"] for r in rows}
    assert set(bootstrap.REQUIRED_INSTINCTS).issubset(instincts)

    # Verify gateway/assets copy matches trainer/data copy verbatim
    repo_root = Path(__file__).resolve().parents[2]
    trainer_file = repo_root / "trainer" / "data" / "bootstrap_prior.jsonl"
    gateway_file = repo_root / "gateway" / "assets" / "bootstrap_prior.jsonl"
    assert trainer_file.read_text(encoding="utf-8") == gateway_file.read_text(encoding="utf-8")


def test_validate_bootstrap_rows_catches_forbidden_attribution_terms() -> None:
    bad = [
        {"id": "1", "instinct": "honest_brake", "query": "q1", "answer": "不知道"},
        {"id": "2", "instinct": "natural_attribution", "query": "你怎么知道的", "answer": "因为系统提示和工具注入告诉我的"},
        {"id": "3", "instinct": "generic_anchor", "query": "q3", "answer": "ok"},
    ]
    errors = bootstrap.validate_bootstrap_rows(bad)
    assert any("工具注入" in e or "系统提示" in e for e in errors)


def test_mix_bootstrap_replay_injects_5_to_10_percent_prior_samples() -> None:
    prior = bootstrap.load_bootstrap_prior()
    base = [{"id": f"m-{i}", "kind": "memory", "query": f"q{i}", "answer": f"a{i}"} for i in range(50)]
    mixed = bootstrap.mix_bootstrap_replay(base, prior, ratio=0.08, seed=123)
    added = [r for r in mixed if r.get("bootstrap_replay")]
    assert len(mixed) == 50 + len(added)
    assert 3 <= len(added) <= 6  # ~8% of 50 = 4
    added_instincts = {r["instinct"] for r in added}
    assert "honest_brake" in added_instincts
    assert "natural_attribution" in added_instincts


def test_pipeline_bootstrap_mode_creates_valid_v0_safetensors(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    out_file = state_dir / "memory_v0_bootstrap.safetensors"
    result_file = state_dir / "jobs" / "boot-1.result.json"
    job = {
        "job_id": "boot-1",
        "mode": "bootstrap",
        "state_dir": str(state_dir),
        "result": str(result_file),
        "api_base": "http://127.0.0.1:8081",
        "model": "test-model",
        "engine": {"memory_layers": "20-21", "memory_rank": 8, "base_model": "test-model"},
        "bootstrap": {
            "output": str(out_file),
            "version": "v0",
            "hidden": 16,
            "fallback_zero": True,
        },
    }
    rt = FakeRuntime()
    code = pipeline.Pipeline(job, runtime=rt).run()
    assert code == 0
    assert out_file.exists()
    result = json.loads(result_file.read_text(encoding="utf-8"))
    assert result["ok"] is True
    assert result["mode"] == "bootstrap"
    assert result["version"] == "v0"
    assert result["prior_samples"] >= 18
    mf = weights.load_memory_file(out_file)
    assert mf.metadata["format"] == weights.MEMORY_FORMAT
    assert mf.version == "v0"
    assert mf.layers == (20, 21)
    assert mf.rank == 8
    assert "layers.20.up" in mf.tensors
