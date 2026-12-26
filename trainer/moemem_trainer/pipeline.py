"""Job pipeline CLI for MoEMem training (CONTRACT.md section 3).

Usage::

    python3 -m moemem_trainer.pipeline --job <job.json>

The process prints one JSON event per line on stdout and logs human-readable
messages to stderr.  The final result JSON is written atomically to
``job.result``.  Exit codes: 0 success, 1 error, 130 cancelled.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import net
from .cancel import Cancellation
from .capture import (
    CaptureClient,
    CaptureData,
    MemoryNotEnabledError,
    StrataLifecycle,
    aligned_tail,
    fetch_engine_status,
    set_capture,
)
from .digest import run_digest
from .errors import (
    CancelledError,
    CaptureError,
    DigestError,
    MoememError,
    PipelineError,
    TrainingCancelled,
)
from .proc import ScriptError
from .generic import select_generic_prompts
from .model import MemoryExpertConfig
from .runtime import Runtime
from .train import (
    GATE_GENERIC_THRESHOLD,
    GATE_MEMORY_THRESHOLD,
    GATE_SEPARATION_THRESHOLD,
    Dataset,
    MemoryTrainer,
    TrainProgress,
    TrainSettings,
    quality_gate_met,
)
from .weights import atomic_write_json, format_layers_range, parse_layers

LOG = logging.getLogger("moemem_trainer")

# Defaults from CONTRACT.md section 0.  Jobs normally pass all of these.
DEFAULT_STATE_DIR = "~/.local/share/moemem"
DEFAULT_API_BASE = "http://127.0.0.1:8081"
DEFAULT_MODEL = "qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs"
DEFAULT_ENGINE: dict[str, Any] = {
    "config": "/data3/dflash2/config-8081.json",
    "stop_script": "/data3/dflash2/stop-dflash2.sh",
    "start_script": "/data3/dflash2/switch-to-dflash2.sh",
    "start_timeout_s": 600,
    "memory_layers": "20-35",
    "memory_rank": 64,
    "base_model": DEFAULT_MODEL,
}
DEFAULT_SETTINGS: dict[str, Any] = {
    "generic_ratio": 0.2,
    "epochs": 80,
    "learning_rate": 0.001,
    "max_generic_prompts": 24,
    "max_queries_per_memory": 3,
    "resume": False,
}

RELOAD_ATTEMPTS = 3
RELOAD_RETRY_SLEEP_S = 0.5
TRAINABLE_MODES = ("digest", "train", "full", "bootstrap")
ANSWER_MAX_TOKENS = 64
MIN_ANSWER_CHARS = 2
MEMORY_ALIGN_TOKENS = 256
GENERIC_ALIGN_TOKENS = 16
PINNED_SAMPLE_WEIGHT = 1.5
DEFAULT_SAMPLE_WEIGHT = 1.0


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def safe_job_id(job_id: str) -> str:
    """Sanitise a job id for use as a directory name."""

    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(job_id)).strip("._")
    return cleaned or "job"


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def build_memory_queries(memory: Mapping[str, Any], max_queries: int) -> list[str]:
    """Queries for one memory, with the contract fallback question."""

    if max_queries <= 0:
        return []
    raw = memory.get("queries")
    queries: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                text = item.strip()
                if text and text not in queries:
                    queries.append(text)
    if not queries:
        summary = str(memory.get("summary") or "").strip()
        queries = [f"关于「{summary}」，你记得什么？"]
    return queries[:max_queries]


def build_memory_prompt(memory: Mapping[str, Any]) -> str:
    """Teacher-mode system prompt for one memory (plus related memories)."""

    summary = str(memory.get("summary") or "").strip()
    detail = str(memory.get("detail") or "").strip() or summary
    lines = ["以下是关于用户的长期记忆，请据此回答：", f"- {detail}"]
    related = memory.get("related_memories")
    if related is None:
        related = memory.get("related")
    if isinstance(related, list):
        for item in related:
            if isinstance(item, Mapping):
                text = str(item.get("detail") or item.get("summary") or "").strip()
            elif isinstance(item, str):
                text = item.strip()
            else:
                text = ""
            if text and text != detail:
                lines.append(f"- {text}")
    return "\n".join(lines)


def sample_weight_for(memory: Mapping[str, Any]) -> float:
    """Per-token loss weight: explicit ``sample_weight`` or pinned 1.5 / 1.0."""

    raw = memory.get("sample_weight")
    if raw is not None:
        try:
            return float(raw)
        except (TypeError, ValueError):
            LOG.warning("ignoring non-numeric sample_weight %r", raw)
    if bool(memory.get("pinned", False)):
        return PINNED_SAMPLE_WEIGHT
    return DEFAULT_SAMPLE_WEIGHT


def parse_reload_response(resp: net.HttpResponse) -> tuple[bool, str | None]:
    """Interpret ``POST /v1/memory/reload`` responses robustly.

    Returns ``(ok, error_message)``.  Any 2xx response without an explicit
    failure marker counts as success (some deployments return ``{"ok":true}``,
    others an empty body).
    """

    if not resp.ok:
        return False, f"HTTP {resp.status}: {resp.error_message()}"
    data = resp.json()
    if isinstance(data, dict):
        if data.get("ok") is False:
            return False, resp.error_message() or "reload rejected"
        err = data.get("error")
        if err:
            if isinstance(err, dict):
                message = err.get("message") or err.get("msg") or err
            else:
                message = err
            return False, str(message)
        return True, None
    # 2xx with a non-JSON body (or JSON null): tolerate.
    return True, None


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------


class Pipeline:
    """Executes one job (digest / train / full) and writes its result file."""

    def __init__(
        self,
        job: Mapping[str, Any],
        *,
        runtime: Runtime | None = None,
        cancel_token: Cancellation | None = None,
        install_signals: bool = True,
    ) -> None:
        if not isinstance(job, Mapping):
            raise PipelineError("job must be a JSON object")
        self.job: dict[str, Any] = dict(job)
        self.runtime = runtime or Runtime()
        self.mode = str(self.job.get("mode") or "").strip()
        self.job_id = str(self.job.get("job_id") or f"job-{int(self.runtime.monotonic())}")
        self._safe_id = safe_job_id(self.job_id)
        self.state_dir = Path(
            str(self.job.get("state_dir") or DEFAULT_STATE_DIR)
        ).expanduser()
        self.result_path = Path(
            str(
                self.job.get("result")
                or (self.state_dir / "jobs" / f"{self._safe_id}.result.json")
            )
        ).expanduser()
        cancel_file = self.job.get("cancel_file")
        if cancel_file is None:
            cancel_file = str(self.state_dir / "jobs" / f"{self._safe_id}.cancel")
        self.cancel = cancel_token or Cancellation(cancel_file, install_signals=install_signals)
        self.api_base = str(self.job.get("api_base") or DEFAULT_API_BASE).rstrip("/")
        self.api_key = str(self.job.get("api_key") or os.environ.get("STRATA_API_KEY", ""))
        self.model = str(self.job.get("model") or DEFAULT_MODEL)
        self.started = self.runtime.monotonic()
        self._strata: StrataLifecycle | None = None
        self._digest_result: dict[str, Any] | None = None
        self._capture_root: Path | None = None
        self._output_path: Path | None = None
        self._checkpoint_path: Path | None = None

    # -- top level --------------------------------------------------------

    def run(self) -> int:
        if self.mode not in TRAINABLE_MODES:
            return self._handle_error(
                f"invalid job.mode {self.mode!r}; expected one of {', '.join(TRAINABLE_MODES)}"
            )
        self.cancel.install()
        try:
            if self.mode == "digest":
                return self._run_digest_mode()
            if self.mode == "train":
                return self._run_train_mode()
            if self.mode == "bootstrap":
                return self._run_bootstrap_mode()
            return self._run_full_mode()
        except TrainingCancelled as exc:
            return self._handle_cancel(
                message=str(exc) or "cancelled during training",
                checkpoint=exc.checkpoint,
                epoch=exc.epoch,
                metrics=exc.metrics,
            )
        except CancelledError as exc:
            return self._handle_cancel(message=str(exc) or "cancelled")
        except MemoryNotEnabledError as exc:
            return self._handle_error(str(exc), digest=self._digest_result)
        except (PipelineError, CaptureError, DigestError, ScriptError, MoememError) as exc:
            return self._handle_error(str(exc), digest=self._digest_result)
        except Exception as exc:  # pragma: no cover - defensive
            LOG.exception("unexpected pipeline failure")
            return self._handle_error(
                f"{type(exc).__name__}: {exc}", digest=self._digest_result
            )
        finally:
            self.cancel.uninstall()

    # -- modes ------------------------------------------------------------

    def _run_digest_mode(self) -> int:
        digest = self._run_digest()
        if self.cancel.is_cancelled():
            raise CancelledError("cancelled after digest")
        result = {"ok": True, "mode": "digest", "digest": digest}
        self._finish_result(result)
        self._emit_result_event(result)
        return 0

    def _run_train_mode(self) -> int:
        fields = self._run_train_phase()
        result = {"ok": True, "mode": "train", **fields}
        self._finish_result(result)
        self._emit_result_event(result)
        return 0

    def _run_bootstrap_mode(self) -> int:
        from . import bootstrap as bootstrap_mod

        boot_job = self.job.get("bootstrap")
        if not isinstance(boot_job, dict):
            boot_job = {}
        prior_rows = bootstrap_mod.load_bootstrap_prior(boot_job.get("prior_path"))
        errors = bootstrap_mod.validate_bootstrap_rows(prior_rows)
        if errors:
            raise PipelineError(f"invalid bootstrap prior dataset: {errors[0]}")
        engine = dict(DEFAULT_ENGINE)
        raw_engine = self.job.get("engine")
        if isinstance(raw_engine, Mapping):
            for key, value in raw_engine.items():
                if value is not None:
                    engine[key] = value
        output_path = Path(
            str(boot_job.get("output") or (self.state_dir / "memory_v0_bootstrap.safetensors"))
        ).expanduser()
        version = str(boot_job.get("version") or "v0")
        if bool(boot_job.get("fallback_zero")):
            bootstrap_mod.create_zero_bootstrap_safetensors(
                output_path,
                layers=engine.get("memory_layers") or "20-35",
                rank=_as_int(engine.get("memory_rank"), 64),
                hidden=_as_int(boot_job.get("hidden"), 2048),
                base_model=str(engine.get("base_model") or self.model),
                version=version,
            )
            fields = {
                "output": str(output_path),
                "version": version,
                "bytes": int(output_path.stat().st_size),
                "layers": str(engine.get("memory_layers") or "20-35"),
                "rank": _as_int(engine.get("memory_rank"), 64),
                "prior_samples": len(prior_rows),
                "fallback_zero": True,
            }
        else:
            dataset_dir = self.state_dir / "capture" / self._safe_id / "bootstrap_dataset"
            dataset_dir.mkdir(parents=True, exist_ok=True)
            from . import augment
            augment.write_jsonl(dataset_dir / "train.jsonl", prior_rows)
            synth_train_job = {
                "trainer": "e2e-v3",
                "model_path": boot_job.get("model_path", ""),
                "augmented_dataset": str(dataset_dir),
                "output": str(output_path),
                "checkpoint": str(self.state_dir / "bootstrap_checkpoint.safetensors"),
                "version": version,
                "bootstrap_replay_ratio": 0.0,
                "memories": [{"id": "bootstrap-prior", "summary": "Bootstrap Prior v0"}],
            }
            settings_raw = dict(DEFAULT_SETTINGS)
            job_settings = self.job.get("settings")
            if isinstance(job_settings, Mapping):
                settings_raw.update(job_settings)
            settings_raw["bootstrap_replay_ratio"] = 0.0
            fields = self._run_e2e_train_phase(synth_train_job["memories"], synth_train_job, settings_raw)
            fields["prior_samples"] = len(prior_rows)
        result = {"ok": True, "mode": "bootstrap", **fields}
        self._finish_result(result)
        self._emit_result_event(result)
        return 0

    def _run_full_mode(self) -> int:
        digest = self._run_digest()
        self._digest_result = digest
        if self.cancel.is_cancelled():
            raise CancelledError("cancelled after digest")
        train_job = self.job.get("train")
        if not isinstance(train_job, dict) or not train_job.get("memories"):
            if isinstance(train_job, dict):
                self.runtime.log_warning(
                    "full mode: job.train has no memories; skipping training"
                )
            result = {"ok": True, "mode": "full", "digest": digest}
            self._finish_result(result)
            self._emit_result_event(result)
            return 0
        fields = self._run_train_phase()
        train_result = {"ok": True, "mode": "train", **fields}
        result: dict[str, Any] = {
            "ok": True,
            "mode": "full",
            "digest": digest,
            "train": train_result,
        }
        # Mirror the train fields at top level for convenience.
        for key in (
            "output",
            "version",
            "bytes",
            "layers",
            "rank",
            "trained_memory_ids",
            "metrics",
            "reloaded",
        ):
            if key in fields:
                result[key] = fields[key]
        self._finish_result(result)
        self._emit_result_event(result)
        return 0

    # -- digest -----------------------------------------------------------

    def _run_digest(self) -> dict[str, Any]:
        digest_job = self.job.get("digest")
        if not isinstance(digest_job, dict):
            raise PipelineError("job.digest is required for digest/full mode")
        turns = digest_job.get("turns")
        if not isinstance(turns, list):
            raise PipelineError("job.digest.turns must be a list")
        existing = digest_job.get("existing_memories")
        if existing is None:
            existing = []
        if not isinstance(existing, list):
            raise PipelineError("job.digest.existing_memories must be a list")
        if self.cancel.is_cancelled():
            raise CancelledError("cancelled before digest")
        self._emit_progress("digest", 0.0, f"calling digest model ({len(turns)} turns)")
        result = run_digest(
            self.runtime,
            api_base=self.api_base,
            api_key=self.api_key,
            model=self.model,
            turns=turns,
            existing_memories=existing,
        )
        self._emit_progress(
            "digest", 1.0, f"digest produced {len(result['items'])} item(s)"
        )
        return result

    # -- train ------------------------------------------------------------

    # -- v3 end-to-end train ---------------------------------------------

    def _run_e2e_train_phase(
        self,
        memories: list[Mapping[str, Any]],
        train_job: Mapping[str, Any],
        settings_raw: Mapping[str, Any],
    ) -> dict[str, Any]:
        from . import augment
        from .e2e_model import build_e2e_model
        from .e2e_train import E2ETrainSettings, E2ETrainer, post_train_eval_http

        job = self.job
        engine = dict(DEFAULT_ENGINE)
        raw_engine = job.get("engine")
        if isinstance(raw_engine, Mapping):
            for key, value in raw_engine.items():
                if value is not None:
                    engine[key] = value
        settings = E2ETrainSettings.from_job(
            settings_raw, engine=engine, train=train_job
        )
        if settings.best_epoch_selection:
            # Best-epoch selection needs the per-epoch checkpoints even when
            # the in-loop held-out evaluator is disabled or sparse.
            settings.save_all_epochs = True
        if not settings.model_path:
            settings.model_path = str(
                train_job.get("model_path")
                or os.environ.get("MOEMEM_MODEL_PATH")
                or "/data2/moemem-hf-base"
            )
        if not settings.base_model:
            settings.base_model = str(engine.get("base_model") or self.model)
        stop_script = str(engine["stop_script"])
        start_script = str(engine["start_script"])
        start_timeout_s = _as_float(engine.get("start_timeout_s"), 600.0)
        version = str(train_job.get("version") or settings.version or "v1")
        output_path = Path(
            str(train_job.get("output") or (self.state_dir / "memory.safetensors"))
        ).expanduser()
        checkpoint_path = Path(
            str(train_job.get("checkpoint") or (self.state_dir / "checkpoint.safetensors"))
        ).expanduser()
        capture_root = self.state_dir / "capture" / self._safe_id
        capture_root.mkdir(parents=True, exist_ok=True)
        self._capture_root = capture_root
        self._output_path = output_path
        self._checkpoint_path = checkpoint_path

        strata = StrataLifecycle(
            self.runtime,
            stop_script=stop_script,
            start_script=start_script,
            api_base=self.api_base,
            api_key=self.api_key,
            start_timeout_s=start_timeout_s,
            cancel_check=self.cancel.is_cancelled,
            log_dir=capture_root,
        )
        self._strata = strata
        chat_fn = augment.make_http_chat_fn(
            self.api_base, self.api_key, model=self.model
        )
        memory_terms: list[str] = []
        for memory in memories:
            for key in ("summary", "detail", "category"):
                value = str(memory.get(key) or "").strip()
                if len(value) >= 4:
                    memory_terms.append(value)
        dataset_dir = capture_root / "augmented"
        prebuilt = str(train_job.get("augmented_dataset") or "").strip()
        if prebuilt:
            dataset_dir = Path(prebuilt).expanduser()
            train_rows = augment.read_jsonl(dataset_dir / "train.jsonl")
            heldout_path = dataset_dir / "heldout_val.jsonl"
            heldout_rows = augment.read_jsonl(heldout_path) if heldout_path.exists() else []
            generic_train = dataset_dir / "generic_train.jsonl"
            generic_rows = augment.read_jsonl(generic_train) if generic_train.exists() else []
        else:
            self._raise_if_cancelled("cancelled before starting Strata")
            self._emit_progress("augment", 0.0, "starting Strata in normal mode for v3 augmentation")
            strata.start_normal(wait=True)
            self._raise_if_cancelled("cancelled after starting Strata")

            def on_augment(phase: str, done: int, total: int, message: str) -> None:
                self._raise_if_cancelled("cancelled during v3 augmentation")
                frac = (done / max(1, total)) if total else 0.0
                self._emit_progress("augment", 0.05 + 0.30 * frac, message)

            raw_generic = train_job.get("generic_prompts")
            generic_prompts = raw_generic if isinstance(raw_generic, list) else None
            dataset = augment.build_augmented_dataset(
                chat_fn,
                memories,
                queries_per_memory=int(settings.queries_per_memory),
                heldout_ratio=float(settings.heldout_ratio),
                generic_prompts=generic_prompts,
                generic_count=int(settings.generic_count),
                seed=int(settings.seed),
                on_progress=on_augment,
            )
            augment.save_augmented_dataset(dataset_dir, dataset)
            train_rows = list(dataset["train"])
            heldout_rows = list(dataset["heldout"])
            generic_rows = list(dataset["generic"])
        self._raise_if_cancelled("cancelled after v3 augmentation")

        # V4 §4.5: automatically mix 5%~10% bootstrap prior replay into daily training.
        from . import bootstrap as bootstrap_mod
        replay_ratio = _as_float(
            train_job.get("bootstrap_replay_ratio", settings_raw.get("bootstrap_replay_ratio", bootstrap_mod.DEFAULT_BOOTSTRAP_REPLAY_RATIO)),
            bootstrap_mod.DEFAULT_BOOTSTRAP_REPLAY_RATIO,
        )
        if replay_ratio > 0.0:
            prior_rows = bootstrap_mod.load_bootstrap_prior(train_job.get("bootstrap_prior_path"))
            if prior_rows:
                train_rows = bootstrap_mod.mix_bootstrap_replay(
                    train_rows, prior_rows, ratio=replay_ratio, seed=int(settings.seed)
                )

        model_path = str(settings.model_path)
        if not Path(model_path).expanduser().exists():
            raise PipelineError(
                f"v3 base model path does not exist: {model_path} "
                "(set job.train.model_path or MOEMEM_MODEL_PATH)"
            )
        # Free dual-V100 VRAM held by Strata before loading the 4-bit PyTorch base.
        self._emit_progress("load", 0.34, "stopping Strata to free GPU VRAM for v3 training")
        strata.stop()
        self._raise_if_cancelled("cancelled after stopping Strata")

        student = None
        tokenizer = None
        trainer = None
        try:
            self._emit_progress("load", 0.35, f"loading 4-bit base model {model_path}")
            student, tokenizer, config = build_e2e_model(
                model_path,
                layers=settings.layers,
                rank=int(settings.rank),
                base_model=settings.base_model,
                version=version,
                device_map=settings.device_map,
                load_in_4bit=bool(settings.load_in_4bit),
                gate_b_init=float(settings.gate_b_init),
                quant_cache_dir=settings.quant_cache_dir or None,
                gradient_checkpointing=bool(settings.gradient_checkpointing),
            )
            self._raise_if_cancelled("cancelled after loading base model")

            trainer = E2ETrainer(student, tokenizer, settings)

            def on_train(progress: Any) -> None:
                frac = (int(progress.epoch) - 1 + 0.5) / max(1, int(progress.epochs))
                extra = ""
                if progress.heldout_accuracy is not None:
                    extra = f" heldout={progress.heldout_accuracy:.3f}"
                self._emit_progress(
                    "train",
                    0.40 + 0.50 * min(1.0, max(0.0, frac)),
                    f"epoch {progress.epoch}/{progress.epochs} step {progress.step}/{progress.total_steps} "
                    f"loss={progress.loss:.5f}{extra}",
                )

            outcome = trainer.train(
                train_rows,
                heldout_rows,
                output_path=output_path,
                checkpoint_path=checkpoint_path,
                version=version,
                cancel_check=self.cancel.is_cancelled,
                progress_callback=on_train,
            )
        finally:
            # Release the 4-bit base model and CUDA cache before Strata restarts.
            del trainer, student, tokenizer
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        self._raise_if_cancelled("cancelled after v3 training")
        self._emit_progress("restart", 0.91, "starting Strata in normal mode after v3 training")
        strata.start_normal(wait=True)
        self._raise_if_cancelled("cancelled after Strata restart")

        best_epoch_selection: dict[str, Any] | None = None
        if settings.best_epoch_selection:
            from .e2e_train import select_best_epoch_candidate

            self._emit_progress("select", 0.915, "blind-evaluating per-epoch checkpoints for Best-Epoch Selection")
            candidates: list[dict[str, Any]] = []
            start_ep = max(1, int(settings.best_epoch_start))
            held_limit = int(settings.best_epoch_heldout_limit)
            gen_limit = int(settings.best_epoch_generic_limit)
            eval_held = heldout_rows[:held_limit] if held_limit > 0 else heldout_rows
            eval_generic = generic_rows[:gen_limit] if gen_limit > 0 else generic_rows
            ep_paths: list[tuple[int, Path]] = []
            for ep in range(start_ep, int(outcome.epochs_run) + 1):
                ep_path = checkpoint_path.with_name(
                    f"{checkpoint_path.stem}_ep{ep}{checkpoint_path.suffix}"
                )
                if ep_path.is_file():
                    ep_paths.append((ep, ep_path))
            for ep, ep_path in ep_paths:
                if self.cancel.is_cancelled():
                    raise CancelledError("cancelled during best-epoch selection")
                reloaded_ep, reload_ep_error = self._reload_weights(ep_path)
                if not reloaded_ep:
                    candidates.append({
                        "epoch": ep, "path": str(ep_path.resolve()), "ok": False,
                        "error": str(reload_ep_error or "reload failed"),
                        "heldout_accuracy": 0.0, "generic_accuracy": 0.0, "contaminated": True,
                    })
                    continue
                try:
                    ev = post_train_eval_http(
                        chat_fn, eval_held, eval_generic, threshold=0.80,
                        max_tokens=128, memory_terms=memory_terms[:16],
                    )
                    candidates.append({
                        "epoch": ep, "path": str(ep_path.resolve()), "ok": True,
                        "heldout_accuracy": float(ev.get("heldout_accuracy", 0.0)),
                        "generic_accuracy": float(ev.get("generic_accuracy", 1.0)),
                        "contaminated": bool(ev.get("contaminated")),
                        "passed": bool(ev.get("passed")),
                        "heldout_total": int(ev.get("heldout_total", 0)),
                        "generic_total": int(ev.get("generic_total", 0)),
                    })
                except Exception as exc:
                    candidates.append({
                        "epoch": ep, "path": str(ep_path.resolve()), "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "heldout_accuracy": 0.0, "generic_accuracy": 0.0, "contaminated": True,
                    })
            best = select_best_epoch_candidate(candidates)
            if best is not None:
                import shutil
                tmp_copy = output_path.with_suffix(output_path.suffix + ".best.tmp")
                shutil.copy2(str(best["path"]), tmp_copy)
                os.replace(tmp_copy, output_path)
            best_epoch_selection = {
                "enabled": True,
                "start_epoch": start_ep,
                "evaluated_epochs": [c["epoch"] for c in candidates],
                "candidates": candidates,
                "best_epoch": int(best["epoch"]) if best is not None else None,
                "selected": best is not None,
                "selected_path": str(best["path"]) if best is not None else None,
                "heldout_limit": held_limit,
                "generic_limit": gen_limit,
            }

        self._emit_progress("reload", 0.92, f"reloading v3 weights from {output_path}")
        reloaded, reload_error = self._reload_weights(output_path)
        if not reloaded:
            self.runtime.log_error(
                f"v3 memory reload failed after training: {reload_error}"
            )
            raise PipelineError(
                f"v3 memory reload failed after training: {reload_error}"
            )

        self._emit_progress("eval", 0.95, "running blind held-out evaluation via Strata")
        threshold = 0.80
        post_eval = post_train_eval_http(
            chat_fn,
            heldout_rows,
            generic_rows,
            threshold=threshold,
            max_tokens=128,
            memory_terms=memory_terms[:16],
        )
        passed = bool(post_eval.get("passed"))
        warning = None
        if not passed:
            warning = (
                "post-train heldout accuracy "
                f"{post_eval.get('heldout_accuracy', 0.0):.3f} below {threshold:.2f} "
                f"(generic_ok={post_eval.get('generic_ok')})"
            )
            self.runtime.log_warning(warning)
        try:
            size_bytes = int(output_path.stat().st_size)
        except OSError:
            size_bytes = 0
        metrics = dict(outcome.metrics)
        metrics["heldout_accuracy"] = float(post_eval.get("heldout_accuracy", 0.0))
        metrics["generic_accuracy"] = float(post_eval.get("generic_accuracy", 1.0))
        metrics["post_train_passed"] = passed
        trained_ids = sorted({str(m.get("id")) for m in memories if m.get("id")})
        fields: dict[str, Any] = {
            "trainer": "e2e-v3",
            "output": str(output_path.resolve()),
            "version": version,
            "bytes": size_bytes,
            "layers": format_layers_range(config.layers),
            "rank": int(config.rank),
            "trained_memory_ids": trained_ids,
            "metrics": metrics,
            "reloaded": True,
            "elapsed_s": round(self._elapsed(), 3),
            "dataset": str(dataset_dir.resolve()),
            "post_eval": post_eval,
            "passed": passed,
            "threshold": threshold,
            "epochs": int(outcome.epochs),
            "epochs_run": int(outcome.epochs_run),
            "checkpoint": str(outcome.checkpoint),
        }
        if outcome.resumed:
            fields["resumed"] = True
        if warning:
            fields["warning"] = warning
        if reload_error:
            fields["reload_error"] = reload_error
        if best_epoch_selection is not None:
            fields["best_epoch_selection"] = best_epoch_selection
            if best_epoch_selection.get("best_epoch") is not None:
                metrics["best_epoch"] = int(best_epoch_selection["best_epoch"])
        return fields

    def _run_train_phase(self) -> dict[str, Any]:
        job = self.job
        train_job = job.get("train")
        if not isinstance(train_job, dict):
            raise PipelineError("job.train is required for train mode")
        memories_raw = train_job.get("memories")
        if not isinstance(memories_raw, list):
            raise PipelineError("job.train.memories must be a list")

        memories: list[Mapping[str, Any]] = []
        for raw in memories_raw:
            if not isinstance(raw, Mapping):
                LOG.warning("ignoring non-object memory entry")
                continue
            # Selection / sleep replay happens in the plugin ledger; the
            # trainer uses the list exactly as passed in.
            memories.append(raw)
        if not memories:
            raise PipelineError(
                "no trainable memories in job.train.memories"
            )

        settings_raw = dict(DEFAULT_SETTINGS)
        job_settings = job.get("settings")
        if isinstance(job_settings, Mapping):
            settings_raw.update(job_settings)
        trainer_mode = str(
            train_job.get("trainer") or settings_raw.get("trainer") or ""
        ).strip().lower()
        if trainer_mode == "e2e-v3":
            return self._run_e2e_train_phase(memories, train_job, settings_raw)
        settings = TrainSettings.from_job(settings_raw)
        max_queries = _as_int(settings_raw.get("max_queries_per_memory"), 3)
        max_generic_prompts = _as_int(settings_raw.get("max_generic_prompts"), 24)

        plan: list[tuple[Mapping[str, Any], str]] = []
        for memory in memories:
            for query in build_memory_queries(memory, max_queries):
                plan.append((memory, query))
        if not plan:
            raise PipelineError(
                "no memory queries to capture (check settings.max_queries_per_memory)"
            )
        raw_generic = train_job.get("generic_prompts")
        generic_prompts = select_generic_prompts(
            raw_generic if isinstance(raw_generic, list) else [],
            len(plan),
            settings.generic_ratio,
            max_generic_prompts,
        )

        engine = dict(DEFAULT_ENGINE)
        raw_engine = job.get("engine")
        if isinstance(raw_engine, Mapping):
            for key, value in raw_engine.items():
                if value is not None:
                    engine[key] = value
        stop_script = str(engine["stop_script"])
        start_script = str(engine["start_script"])
        start_timeout_s = _as_float(engine.get("start_timeout_s"), 600.0)
        expected_layers = parse_layers(engine.get("memory_layers") or "20-35")
        expected_rank = _as_int(engine.get("memory_rank"), 64)
        base_model = str(engine.get("base_model") or self.model)
        version = str(train_job.get("version") or "v1")
        output_path = Path(
            str(train_job.get("output") or (self.state_dir / "memory.safetensors"))
        ).expanduser()
        checkpoint_path = Path(
            str(train_job.get("checkpoint") or (self.state_dir / "checkpoint.safetensors"))
        ).expanduser()
        capture_root = self.state_dir / "capture" / self._safe_id
        capture_root.mkdir(parents=True, exist_ok=True)
        self._capture_root = capture_root
        self._output_path = output_path
        self._checkpoint_path = checkpoint_path

        strata = StrataLifecycle(
            self.runtime,
            stop_script=stop_script,
            start_script=start_script,
            api_base=self.api_base,
            api_key=self.api_key,
            start_timeout_s=start_timeout_s,
            cancel_check=self.cancel.is_cancelled,
            log_dir=capture_root,
        )
        self._strata = strata

        # Step 2-3: stop Strata and start the capture instance.
        self._emit_progress("capture", 0.0, "stopping Strata")
        self._raise_if_cancelled("cancelled before stopping Strata")
        strata.stop()
        self._emit_progress("capture", 0.02, "starting Strata in capture mode")
        self._raise_if_cancelled("cancelled before starting capture instance")
        strata.start_capture()
        self._raise_if_cancelled("cancelled after starting capture instance")

        try:
            set_capture(self.runtime, self.api_base, self.api_key, True)
            # Verify engine memory status before touching capture endpoints.
            self._emit_progress("capture", 0.05, "checking engine memory status")
            status = fetch_engine_status(self.runtime, self.api_base, self.api_key)
            if status.layers and tuple(sorted(status.layers)) != tuple(expected_layers):
                raise CaptureError(
                    f"engine memory layers {format_layers_range(status.layers)} do not match "
                    f"job engine.memory_layers {format_layers_range(expected_layers)}; "
                    "fix the engine config or the job"
                )
            if status.rank and status.rank != expected_rank:
                raise CaptureError(
                    f"engine memory rank {status.rank} does not match job "
                    f"engine.memory_rank {expected_rank}; fix the engine config or the job"
                )
            if not status.capture:
                raise CaptureError(
                    "engine memory capture is not enabled (status.capture=false); make sure "
                    "the engine exposes /v1/memory/capture and /v1/memory/capture/flush "
                    "(or honors STRATA_MOEMEM_CAPTURE=1)"
                )
            layers = tuple(status.layers) if status.layers else tuple(expected_layers)
            layers = tuple(sorted(layers))
            rank = int(status.rank or expected_rank)
            hidden = int(status.hidden or 0)

            # Step 4-5: capture memory and generic samples.
            client = CaptureClient(self.runtime, self.api_base, self.api_key, self.model)
            base_arrays: list[np.ndarray] = []
            teacher_arrays: list[np.ndarray] = []
            kinds: list[str] = []
            memory_ids: list[str] = []
            queries_record: list[str] = []
            sample_weights: list[float] = []
            trained_memory_ids: list[str] = []
            total_steps = max(1, len(plan) + len(generic_prompts))
            done = 0
            seq = 0

            def check_capture(cap: CaptureData, label: str) -> None:
                nonlocal hidden
                if tuple(cap.layers) != tuple(expected_layers):
                    raise CaptureError(
                        f"{label}: capture layers {format_layers_range(cap.layers)} do not match "
                        f"engine memory layers {format_layers_range(expected_layers)}"
                    )
                if hidden and cap.hidden != hidden:
                    raise CaptureError(
                        f"{label}: capture hidden {cap.hidden} does not match engine hidden {hidden}"
                    )
                if not hidden:
                    hidden = cap.hidden

            for memory, query in plan:
                self._raise_if_cancelled("cancelled during capture")
                memory_id = str(memory.get("id") or "")
                memory_prompt = build_memory_prompt(memory)
                base_dir = capture_root / f"{seq}_base"
                teacher_dir = capture_root / f"{seq}_teacher"
                try:
                    answer = client.generate(
                        [
                            {"role": "system", "content": memory_prompt},
                            {"role": "user", "content": query},
                        ],
                        max_tokens=ANSWER_MAX_TOKENS,
                        temperature=0.0,
                        reasoning_effort="off",
                    )
                except MemoryNotEnabledError:
                    raise
                except CaptureError as exc:
                    raise CaptureError(
                        f"teacher answer generation failed for memory {memory_id!r} "
                        f"(query {query!r}): {exc}"
                    ) from exc
                if len(answer.strip()) < MIN_ANSWER_CHARS:
                    done += 1
                    LOG.warning(
                        "skipping memory %r query %r: teacher answer too short",
                        memory_id,
                        query,
                    )
                    self._emit_progress(
                        "capture",
                        0.05 + 0.85 * (done / total_steps),
                        f"skipped memory {memory_id} query {done}/{len(plan)} "
                        "(answer too short)",
                    )
                    continue
                base_msgs = [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": answer},
                ]
                teacher_msgs = [
                    {"role": "system", "content": memory_prompt},
                    *base_msgs,
                ]
                try:
                    client.clear()
                    client.chat(teacher_msgs, max_tokens=1, reasoning_effort="off")
                    teacher_cap = client.flush(teacher_dir)
                    client.clear()
                    client.chat(base_msgs, max_tokens=1, reasoning_effort="off")
                    base_cap = client.flush(base_dir)
                except MemoryNotEnabledError:
                    raise
                except CaptureError as exc:
                    raise CaptureError(
                        f"capture failed for memory {memory_id!r} (query {query!r}): {exc}"
                    ) from exc
                check_capture(base_cap, f"{seq}_base")
                check_capture(teacher_cap, f"{seq}_teacher")
                try:
                    base_arr, teacher_arr = aligned_tail(
                        base_cap.array,
                        teacher_cap.array,
                        max_tokens=MEMORY_ALIGN_TOKENS,
                        drop_last=True,
                    )
                except CaptureError as exc:
                    done += 1
                    LOG.warning(
                        "skipping memory %r query %r: %s", memory_id, query, exc
                    )
                    self._emit_progress(
                        "capture",
                        0.05 + 0.85 * (done / total_steps),
                        f"skipped memory {memory_id} query {done}/{len(plan)} "
                        f"({exc})",
                    )
                    continue
                base_arrays.append(base_arr)
                teacher_arrays.append(teacher_arr)
                tokens = int(base_arr.shape[0])
                kinds.extend(["memory"] * tokens)
                memory_ids.extend([memory_id] * tokens)
                queries_record.extend([query] * tokens)
                weight = sample_weight_for(memory)
                sample_weights.extend([weight] * tokens)
                if memory_id and memory_id not in trained_memory_ids:
                    trained_memory_ids.append(memory_id)
                seq += 1
                done += 1
                self._emit_progress(
                    "capture",
                    0.05 + 0.85 * (done / total_steps),
                    f"captured memory {memory_id} query {done}/{len(plan)} "
                    f"tokens={base_arr.shape[0]}",
                )

            for prompt in generic_prompts:
                self._raise_if_cancelled("cancelled during capture")
                base_dir = capture_root / f"{seq}_base"
                try:
                    answer = client.generate(
                        [{"role": "user", "content": prompt}],
                        max_tokens=ANSWER_MAX_TOKENS,
                        temperature=0.0,
                        reasoning_effort="off",
                    )
                except MemoryNotEnabledError:
                    raise
                except CaptureError as exc:
                    raise CaptureError(
                        f"generic answer generation failed for prompt {prompt!r}: {exc}"
                    ) from exc
                if len(answer.strip()) < MIN_ANSWER_CHARS:
                    done += 1
                    LOG.warning("skipping generic prompt %r: answer too short", prompt)
                    self._emit_progress(
                        "capture",
                        0.05 + 0.85 * (done / total_steps),
                        f"skipped generic sample {done - len(plan)}/{len(generic_prompts)} "
                        "(answer too short)",
                    )
                    continue
                base_msgs = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ]
                try:
                    client.clear()
                    client.chat(base_msgs, max_tokens=1, reasoning_effort="off")
                    base_cap = client.flush(base_dir)
                except MemoryNotEnabledError:
                    raise
                except CaptureError as exc:
                    raise CaptureError(
                        f"capture failed for generic prompt {prompt!r}: {exc}"
                    ) from exc
                check_capture(base_cap, f"{seq}_base")
                try:
                    base_arr, teacher_arr = aligned_tail(
                        base_cap.array,
                        base_cap.array,
                        max_tokens=GENERIC_ALIGN_TOKENS,
                        drop_last=True,
                    )
                except CaptureError as exc:
                    done += 1
                    LOG.warning("skipping generic prompt %r: %s", prompt, exc)
                    self._emit_progress(
                        "capture",
                        0.05 + 0.85 * (done / total_steps),
                        f"skipped generic sample {done - len(plan)}/"
                        f"{len(generic_prompts)} ({exc})",
                    )
                    continue
                base_arrays.append(base_arr)
                teacher_arrays.append(teacher_arr.copy())
                tokens = int(base_arr.shape[0])
                kinds.extend(["generic"] * tokens)
                memory_ids.extend([""] * tokens)
                queries_record.extend([prompt] * tokens)
                sample_weights.extend(
                    [DEFAULT_SAMPLE_WEIGHT] * tokens
                )
                seq += 1
                done += 1
                self._emit_progress(
                    "capture",
                    0.05 + 0.85 * (done / total_steps),
                    f"captured generic sample {done - len(plan)}/{len(generic_prompts)}",
                )

            if hidden <= 0:
                raise CaptureError("engine did not report a hidden dimension and no capture data exists")
            if not base_arrays:
                raise CaptureError(
                    "no usable capture samples: every generated answer was empty or too short"
                )
            if not trained_memory_ids:
                raise CaptureError(
                    "no memory answers captured: every teacher answer was empty or too short"
                )

        finally:
            try:
                set_capture(self.runtime, self.api_base, self.api_key, False)
            except CaptureError as exc:
                self.runtime.log_warning(
                    f"failed to disable engine memory capture: {exc}"
                )

        # Step 6: stop the capture instance and save dataset.npz.
        self._emit_progress("capture", 0.92, "stopping capture-mode Strata")
        strata.stop()
        self._raise_if_cancelled("cancelled before training")
        self._emit_progress("capture", 0.95, "saving dataset.npz")
        dataset = Dataset(
            base=np.concatenate(base_arrays, axis=0).astype(np.float32, copy=False),
            teacher=np.concatenate(teacher_arrays, axis=0).astype(
                np.float32, copy=False
            ),
            kinds=np.asarray(kinds, dtype=str),
            memory_ids=np.asarray(memory_ids, dtype=str),
            layers=layers,
            hidden=hidden,
            queries=np.asarray(queries_record, dtype=str),
            sample_weights=np.asarray(sample_weights, dtype=np.float32),
        )
        dataset_path = capture_root / "dataset.npz"
        dataset.save(dataset_path)
        self.runtime.log_info(
            f"dataset saved to {dataset_path}: {dataset.memory_count} memory, "
            f"{dataset.generic_count} generic sample(s), layers={format_layers_range(layers)}, "
            f"hidden={hidden}, rank={rank}"
        )
        self._emit_progress(
            "capture",
            1.0,
            f"dataset saved: {dataset.size} samples "
            f"({dataset.memory_count} memory, {dataset.generic_count} generic)",
        )

        # Step 7: train.
        config = MemoryExpertConfig(
            layers=layers,
            rank=rank,
            hidden=hidden,
            base_model=base_model,
            version=version,
        )
        self._emit_progress(
            "train",
            0.0,
            f"starting training: {dataset.size} samples, {settings.epochs} epochs, version {version}",
        )
        self._raise_if_cancelled("cancelled before training")
        trainer = MemoryTrainer(config, dataset, settings)
        self.runtime.log_info(
            f"training on {trainer.device} (torch {trainer.torch.__version__})"
        )

        def on_progress(progress: TrainProgress) -> None:
            fraction = progress.epoch / max(1, progress.epochs)
            self._emit_progress(
                "train",
                min(1.0, max(0.0, fraction)),
                f"epoch {progress.epoch}/{progress.epochs} "
                f"loss={progress.loss:.6f} "
                f"memory_gate={progress.memory_gate_mean:.6f} "
                f"generic_gate={progress.generic_gate_mean:.6f}",
            )

        outcome = trainer.train(
            output_path=output_path,
            checkpoint_path=checkpoint_path,
            version=version,
            cancel_check=self.cancel.is_cancelled,
            progress_callback=on_progress,
        )
        if not quality_gate_met(outcome.metrics):
            self.runtime.log_warning(
                "training finished below v2 gate quality thresholds "
                f"(memory_gate_mean={outcome.metrics.get('memory_gate_mean', 0.0):.4f} "
                f">= {GATE_MEMORY_THRESHOLD}, "
                f"generic_gate_mean={outcome.metrics.get('generic_gate_mean', 1.0):.4f} "
                f"<= {GATE_GENERIC_THRESHOLD}, "
                f"gate_separation={outcome.metrics.get('gate_separation', 0.0):.4f} "
                f">= {GATE_SEPARATION_THRESHOLD})"
            )
        self._emit_progress(
            "train",
            1.0,
            f"training finished: loss={outcome.metrics.get('loss', 0.0):.6f} "
            f"epochs={outcome.epochs}",
        )
        self._raise_if_cancelled("cancelled after training")

        # Step 9: start Strata normally and wait for health.
        self._emit_progress("restart", 0.0, "starting Strata in normal mode")
        strata.start_normal(wait=True)
        self._emit_progress("restart", 1.0, "Strata is healthy")
        self._raise_if_cancelled("cancelled after Strata restart")

        # Step 10: reload the new weights into the running engine.
        self._emit_progress(
            "reload", 0.0, f"reloading memory weights from {output_path}"
        )
        reloaded, reload_error = self._reload_weights(output_path)
        if reloaded:
            self._emit_progress("reload", 1.0, "memory weights reloaded")
        else:
            self._emit_progress(
                "reload", 1.0, f"memory reload failed: {reload_error}"
            )
            self.runtime.log_error(
                f"memory reload failed after training: {reload_error}"
            )

        try:
            size_bytes = int(output_path.stat().st_size)
        except OSError:
            size_bytes = 0
        fields: dict[str, Any] = {
            "output": str(output_path.resolve()),
            "version": version,
            "bytes": size_bytes,
            "layers": format_layers_range(layers),
            "rank": int(rank),
            "trained_memory_ids": list(trained_memory_ids),
            "metrics": dict(outcome.metrics),
            "reloaded": bool(reloaded),
            "elapsed_s": round(self._elapsed(), 3),
        }
        if reload_error:
            fields["reload_error"] = reload_error
        if outcome.resumed:
            fields["resumed"] = True
        if outcome.epochs_run != outcome.epochs:
            fields["epochs_run"] = int(outcome.epochs_run)
        return fields

    def _reload_weights(self, output_path: Path) -> tuple[bool, str | None]:
        url = net.url_join(self.api_base, "/v1/memory/reload")
        payload = {"path": str(output_path.resolve())}
        last_error: str | None = None
        for attempt in range(1, RELOAD_ATTEMPTS + 1):
            self._raise_if_cancelled("cancelled while reloading memory weights")
            try:
                resp = self.runtime.http_request(
                    "POST", url, payload, api_key=self.api_key, timeout=60.0
                )
            except net.HttpConnectionError as exc:
                last_error = str(exc)
            else:
                ok, error = parse_reload_response(resp)
                if ok:
                    return True, None
                last_error = error
            self.runtime.log_warning(
                f"memory reload attempt {attempt}/{RELOAD_ATTEMPTS} failed: {last_error}"
            )
            if attempt < RELOAD_ATTEMPTS:
                self.runtime.sleep(RELOAD_RETRY_SLEEP_S)
        return False, last_error

    # -- results / events -------------------------------------------------

    def _elapsed(self) -> float:
        return max(0.0, self.runtime.monotonic() - self.started)

    def _emit_progress(self, phase: str, progress: float, message: str) -> None:
        value = min(1.0, max(0.0, float(progress)))
        self.runtime.emit(
            {
                "type": "progress",
                "phase": phase,
                "progress": round(value, 4),
                "message": message,
            }
        )

    def _emit_result_event(self, payload: Mapping[str, Any]) -> None:
        event: dict[str, Any] = {
            "type": "result",
            "ok": bool(payload.get("ok", False)),
        }
        if payload.get("mode"):
            event["mode"] = payload["mode"]
        if payload.get("cancelled"):
            event["cancelled"] = True
        if payload.get("error"):
            event["error"] = payload["error"]
        self.runtime.emit(event)

    def _finish_result(self, payload: dict[str, Any]) -> None:
        payload.setdefault("job_id", self.job_id)
        payload["elapsed_s"] = round(self._elapsed(), 3)
        try:
            atomic_write_json(self.result_path, payload)
        except OSError as exc:
            self.runtime.log_error(
                f"failed to write result file {self.result_path}: {exc}"
            )

    def _handle_error(self, error: str, *, digest: dict[str, Any] | None = None) -> int:
        self.runtime.log_error(f"job failed: {error}")
        self._restore_after_failure()
        result: dict[str, Any] = {
            "ok": False,
            "mode": self.mode,
            "error": error,
        }
        if digest is not None:
            result["digest"] = digest
        if self.mode == "full" and digest is not None:
            result["train"] = {"ok": False, "error": error}
        self._finish_result(result)
        self._emit_result_event(result)
        return 1

    def _handle_cancel(
        self,
        *,
        message: str = "cancelled",
        checkpoint: str | None = None,
        epoch: int | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> int:
        self.runtime.log_warning(f"job cancelled: {message}")
        self._restore_after_cancel()
        result: dict[str, Any] = {
            "ok": False,
            "cancelled": True,
            "mode": self.mode,
            "error": message,
        }
        if checkpoint:
            result["checkpoint"] = checkpoint
        if epoch is not None:
            result["epoch"] = int(epoch)
        if metrics:
            result["metrics"] = dict(metrics)
        if self._digest_result is not None:
            result["digest"] = self._digest_result
        if self.mode == "full":
            train_info: dict[str, Any] = {
                "ok": False,
                "cancelled": True,
                "error": message,
            }
            if checkpoint:
                train_info["checkpoint"] = checkpoint
            if epoch is not None:
                train_info["epoch"] = int(epoch)
            if metrics:
                train_info["metrics"] = dict(metrics)
            result["train"] = train_info
        self._finish_result(result)
        self._emit_result_event(result)
        return 130

    # -- Strata restoration ----------------------------------------------

    def _restore_after_cancel(self) -> None:
        strata = self._strata
        if strata is None or not strata.needs_restore:
            return
        try:
            strata.restore_detached()
        except Exception as exc:
            self.runtime.log_error(
                f"failed to spawn detached Strata restore after cancel: {exc}"
            )

    def _restore_after_failure(self) -> None:
        strata = self._strata
        if strata is None or not strata.needs_restore:
            return
        try:
            ok = strata.restore(wait=True)
            if not ok:
                self.runtime.log_error(
                    "Strata restore after failure did not complete; check Strata manually"
                )
        except Exception as exc:
            self.runtime.log_error(f"Strata restore after failure raised: {exc}")

    def _raise_if_cancelled(self, message: str = "cancelled") -> None:
        if self.cancel.is_cancelled():
            raise CancelledError(message)


# ---------------------------------------------------------------------------
# public helpers / CLI
# ---------------------------------------------------------------------------


def run_job(
    job: Mapping[str, Any],
    *,
    runtime: Runtime | None = None,
    cancel_token: Cancellation | None = None,
    install_signals: bool = True,
) -> int:
    """Run one job in-process and return the exit code."""

    pipeline = Pipeline(
        job,
        runtime=runtime,
        cancel_token=cancel_token,
        install_signals=install_signals,
    )
    return pipeline.run()


def _configure_logging() -> None:
    level = os.environ.get("MOEMEM_TRAINER_LOG", "INFO").upper()
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m moemem_trainer.pipeline",
        description="MoEMem digest/train job runner",
    )
    parser.add_argument("--job", required=True, help="path to the job JSON file")
    args = parser.parse_args(argv)
    _configure_logging()
    runtime = Runtime()
    job_path = Path(args.job)
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        message = f"cannot read job file {job_path}: {exc}"
        LOG.error(message)
        runtime.emit({"type": "result", "ok": False, "error": message})
        return 1
    try:
        pipeline = Pipeline(job, runtime=runtime)
    except Exception as exc:
        message = f"invalid job: {exc}"
        LOG.error(message)
        runtime.emit({"type": "result", "ok": False, "error": message})
        return 1
    return pipeline.run()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
