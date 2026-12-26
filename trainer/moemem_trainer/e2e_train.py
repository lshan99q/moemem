"""V3 end-to-end token-level context distillation trainer for MoEMem."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import augment
from .e2e_model import (
    E2EMemoryExpert, E2EStudentModel, build_e2e_model, kl_topk_loss,
)
from .model import MemoryExpertConfig, utc_now_iso
from .weights import load_memory_file, parse_layers


@dataclass
class E2ETrainSettings:
    epochs: int = 8
    max_epochs: int = 8
    learning_rate: float = 5e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    rank: int = 256
    layers: str = "20-35"
    temperature: float = 2.0
    ce_weight: float = 0.5
    kl_weight: float = 0.5
    generic_kl_weight: float = 1.0
    delta_penalty_weight: float = 0.05
    pinned_weight: float = 1.5
    micro_batch_size: int = 1
    grad_accum: int = 8
    topk: int = 32
    max_seq_len: int = 2048
    seed: int = 1234
    early_stop_patience: int = 2
    min_epochs: int = 2
    base_model: str = ""
    model_path: str = ""
    device_map: str = "balanced"
    load_in_4bit: bool = True
    gate_b_init: float = 0.0
    version: str = "v1"
    resume: bool = False
    queries_per_memory: int = 24
    heldout_ratio: float = 0.2
    generic_count: int = 60
    max_new_tokens: int = 64

    @classmethod
    def from_job(cls, settings: Mapping[str, Any] | None = None, *, engine: Mapping[str, Any] | None = None, train: Mapping[str, Any] | None = None) -> "E2ETrainSettings":
        s = dict(settings or {})
        eng = dict(engine or {})
        tr = dict(train or {})
        fields = cls.__dataclass_fields__
        kwargs: dict[str, Any] = {}
        for key in fields:
            if key in s and s[key] is not None:
                kwargs[key] = s[key]
        if s.get("learning_rate") is not None:
            kwargs["learning_rate"] = float(s["learning_rate"])
        if s.get("epochs") is not None:
            kwargs["epochs"] = int(s["epochs"])
        if s.get("rank") is None and eng.get("memory_rank") is not None:
            kwargs["rank"] = int(eng["memory_rank"])
        if s.get("layers") is None and eng.get("memory_layers"):
            kwargs["layers"] = str(eng["memory_layers"])
        if not kwargs.get("base_model") and eng.get("base_model"):
            kwargs["base_model"] = str(eng["base_model"])
        if not kwargs.get("version") and tr.get("version"):
            kwargs["version"] = str(tr["version"])
        if s.get("resume") is None and tr.get("resume") is not None:
            kwargs["resume"] = bool(tr["resume"])
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def effective_epochs(self) -> int:
        return max(1, min(int(self.epochs), int(self.max_epochs)))


@dataclass
class E2EProgress:
    epoch: int
    epochs: int
    step: int = 0
    total_steps: int = 0
    loss: float = 0.0
    ce: float = 0.0
    kl: float = 0.0
    generic_kl: float = 0.0
    delta_penalty: float = 0.0
    heldout_accuracy: float | None = None
    lr: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class E2ETrainOutcome:
    output: str
    checkpoint: str
    metrics: dict[str, Any]
    epochs: int
    epochs_run: int
    resumed: bool
    elapsed_s: float
    history: list[dict[str, Any]] = field(default_factory=list)


def _encode(tokenizer: Any, text: str, *, add_special_tokens: bool = False) -> list[int]:
    fn = getattr(tokenizer, "encode", None)
    if callable(fn):
        out = fn(text, add_special_tokens=add_special_tokens)
    else:
        out = tokenizer(text, add_special_tokens=add_special_tokens)
    if hasattr(out, "input_ids"):
        out = out.input_ids
    if isinstance(out, torch.Tensor):
        out = out.tolist()
    if isinstance(out, Mapping) and "input_ids" in out:
        out = out["input_ids"]
    if isinstance(out, list) and out and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in (out or [])]


def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    fn = getattr(tokenizer, "decode", None)
    if callable(fn):
        try:
            return str(fn(list(ids), skip_special_tokens=True))
        except TypeError:
            return str(fn(list(ids)))
    return " ".join(str(int(x)) for x in ids)


def build_chat_prompt_ids(tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> list[int]:
    text = None
    template = getattr(tokenizer, "apply_chat_template", None)
    if callable(template):
        # Strata serves Qwen4 with reasoning_effort=off; the HF template defaults
        # to high reasoning and would inject extra system text + an open  thinking
        # block, breaking teacher/student/Strata parity.  Prefer enable_thinking
        # (same output as reasoning_effort='off' on Qwen4), then reasoning_effort.
        attempts = (
            {"enable_thinking": False},
            {"reasoning_effort": "off"},
            {},
        )
        for extra in attempts:
            try:
                candidate = template(
                    [dict(m) for m in messages],
                    tokenize=False,
                    add_generation_prompt=True,
                    **extra,
                )
            except Exception:
                continue
            if isinstance(candidate, str) and candidate:
                text = candidate
                break
    if not isinstance(text, str) or not text:
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append("<|im_start|>" + str(role) + "\n" + str(content) + "<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        text = "".join(parts)
    ids = _encode(tokenizer, text, add_special_tokens=False)
    if not ids:
        bos = getattr(tokenizer, "bos_token_id", None)
        if bos is None:
            bos = getattr(tokenizer, "eos_token_id", None)
        ids = [int(bos) if bos is not None else 1]
    return ids


def answer_token_ids(tokenizer: Any, answer: str) -> list[int]:
    ids = _encode(tokenizer, str(answer or "").strip(), add_special_tokens=False)
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None and (not ids or ids[-1] != int(eos)):
        ids.append(int(eos))
    if not ids:
        ids = [0]
    return ids


def make_memory_messages(row: Mapping[str, Any], *, teacher: bool) -> list[dict[str, str]]:
    query = str(row.get("query") or "")
    memory = row.get("memory") if row.get("kind", "memory") == "memory" else None
    messages: list[dict[str, str]] = []
    if teacher and memory:
        messages.append({"role": "system", "content": augment.build_memory_prompt(memory)})
    messages.append({"role": "user", "content": query})
    return messages


def tokenize_sample(tokenizer: Any, row: Mapping[str, Any], *, max_seq_len: int = 2048) -> dict[str, Any]:
    teacher_prompt = build_chat_prompt_ids(tokenizer, make_memory_messages(row, teacher=True))
    student_prompt = build_chat_prompt_ids(tokenizer, make_memory_messages(row, teacher=False))
    ans_ids = answer_token_ids(tokenizer, str(row.get("answer") or ""))
    max_prompt = max(1, int(max_seq_len) - len(ans_ids))
    if len(teacher_prompt) > max_prompt:
        teacher_prompt = teacher_prompt[-max_prompt:]
    if len(student_prompt) > max_prompt:
        student_prompt = student_prompt[-max_prompt:]
    return {
        "teacher_ids": teacher_prompt + ans_ids,
        "teacher_prompt_len": len(teacher_prompt),
        "student_ids": student_prompt + ans_ids,
        "student_prompt_len": len(student_prompt),
        "answer_ids": ans_ids,
    }


def extract_answer_topk(logits: torch.Tensor, prompt_len: int, n_answer: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return top-K indices/values for answer-token prediction positions."""
    total = logits.shape[-2]
    n = min(int(n_answer), max(0, total - int(prompt_len) + 1))
    k = min(int(k), logits.shape[-1])
    if n <= 0:
        return torch.zeros((0, k), dtype=torch.long), torch.full((0, k), float("-inf"))
    start = max(0, int(prompt_len) - 1)
    sel = logits[0, start:start + n, :].float()
    vals, idx = torch.topk(sel, k=k, dim=-1)
    if n < int(n_answer):
        pad_i = torch.zeros((int(n_answer) - n, k), dtype=torch.long)
        pad_v = torch.full((int(n_answer) - n, k), float("-inf"))
        idx = torch.cat([idx, pad_i], dim=0)
        vals = torch.cat([vals, pad_v], dim=0)
    return idx.cpu(), vals.cpu()


def prepare_training_samples(
    student: E2EStudentModel,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    topk: int = 32,
    max_seq_len: int = 2048,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    device = student.device
    for idx, row in enumerate(rows):
        tok = tokenize_sample(tokenizer, row, max_seq_len=max_seq_len)
        teacher_ids = torch.tensor([tok["teacher_ids"]], dtype=torch.long, device=device)
        with torch.no_grad():
            teacher_logits = student.forward_logits(teacher_ids, use_memory=False)
        t_idx, t_val = extract_answer_topk(teacher_logits, tok["teacher_prompt_len"], len(tok["answer_ids"]), topk)
        prepared.append({
            "kind": str(row.get("kind") or "memory"),
            "memory_id": str(row.get("memory_id") or ""),
            "query": str(row.get("query") or ""),
            "reference": str(row.get("answer") or ""),
            "style": str(row.get("style") or ""),
            "sample_weight": float(row.get("sample_weight", 1.5 if row.get("pinned") else 1.0)),
            "student_ids": torch.tensor([tok["student_ids"]], dtype=torch.long),
            "student_prompt_len": int(tok["student_prompt_len"]),
            "answer_ids": torch.tensor(tok["answer_ids"], dtype=torch.long),
            "teacher_indices": t_idx,
            "teacher_values": t_val,
        })
        if on_progress:
            on_progress(idx + 1, len(rows))
    return prepared


def _to_ids(out: Any) -> list[int]:
    if isinstance(out, torch.Tensor):
        out = out.tolist()
    if isinstance(out, list) and out and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in (out or [])]


def generate_answer(student: E2EStudentModel, tokenizer: Any, query: str, *, max_new_tokens: int = 64) -> str:
    prompt = build_chat_prompt_ids(tokenizer, [{"role": "user", "content": query}])
    ids = torch.tensor([prompt], dtype=torch.long, device=student.device)
    eos = getattr(tokenizer, "eos_token_id", None)
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = eos if eos is not None else 0
    out = student.generate(ids, max_new_tokens=max_new_tokens, eos_token_id=eos, pad_token_id=pad)
    if isinstance(out, str):
        return out.strip()
    all_ids = _to_ids(out)
    return _decode(tokenizer, all_ids[len(prompt):]).strip()


def normalize_text(text: str) -> str:
    value = str(text or "").lower()
    value = re.sub(r"<think>.*?</think>", "", value, flags=re.S | re.I)
    value = re.sub(r"[\s\W_]+", "", value, flags=re.UNICODE)
    return value


def extract_key_terms(text: str) -> list[str]:
    value = str(text or "").lower()
    terms: list[str] = []
    terms.extend(re.findall(r"\d+(?:\.\d+)?", value))
    terms.extend(re.findall(r"[a-z]{2,}", value))
    for run in re.findall(r"[\u4e00-\u9fff]+", value):
        if len(run) <= 2:
            terms.append(run)
        else:
            terms.extend(run[i:i + 2] for i in range(len(run) - 1))
    seen: set[str] = set()
    out: list[str] = []
    for term in terms:
        if term and term not in seen:
            seen.add(term)
            out.append(term)
    return out


def judge_answer(generated: str, reference: str, *, expected_keywords: Sequence[str] | None = None, min_overlap: float = 0.5) -> bool:
    """Keyword / character-overlap judge for short answers."""
    gen_norm = normalize_text(generated)
    if not gen_norm:
        return False
    if expected_keywords:
        keys = [normalize_text(k) for k in expected_keywords if normalize_text(k)]
        if keys:
            return all(k in gen_norm for k in keys)
    ref_norm = normalize_text(reference)
    if not ref_norm:
        return bool(gen_norm)
    if ref_norm in gen_norm or gen_norm in ref_norm:
        return True
    terms = extract_key_terms(reference)
    if not terms:
        return False
    matched = sum(1 for term in terms if term in gen_norm)
    return (matched / len(terms)) >= float(min_overlap)


def evaluate_heldout(
    student: E2EStudentModel,
    tokenizer: Any,
    heldout_rows: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 64,
    judge: Callable[[str, str], bool] | None = None,
) -> dict[str, Any]:
    judge_fn = judge or judge_answer
    details: list[dict[str, Any]] = []
    correct = 0
    if not heldout_rows:
        return {"accuracy": 0.0, "correct": 0, "total": 0, "details": []}
    for row in heldout_rows:
        try:
            got = generate_answer(student, tokenizer, str(row.get("query") or ""), max_new_tokens=max_new_tokens)
            row_err = None
        except Exception as exc:
            got = ""
            row_err = str(exc)
        ok = judge_fn(got, str(row.get("answer") or ""))
        correct += int(ok)
        item = {"memory_id": row.get("memory_id"), "query": row.get("query"), "generated": got, "reference": row.get("answer"), "correct": ok}
        if row_err:
            item["error"] = row_err
        details.append(item)
    return {"accuracy": correct / len(heldout_rows), "correct": correct, "total": len(heldout_rows), "details": details}


class E2ETrainer:
    """Token-level CE + top-K KL distillation with FP32 master expert weights."""

    def __init__(self, student: E2EStudentModel, tokenizer: Any, settings: E2ETrainSettings):
        self.student = student
        self.tokenizer = tokenizer
        self.settings = settings
        self.expert = student.expert
        self.device = next(self.expert.parameters()).device
        self.optimizer: torch.optim.Optimizer | None = None
        self.train_samples: list[dict[str, Any]] = []
        self.heldout_rows: list[dict[str, Any]] = []

    def _setup_optimizer(self) -> torch.optim.Optimizer:
        self.optimizer = torch.optim.AdamW(
            [p for p in self.expert.parameters() if p.requires_grad],
            lr=float(self.settings.learning_rate),
            weight_decay=float(self.settings.weight_decay),
        )
        return self.optimizer

    def _lr_at(self, step: int, total_steps: int) -> float:
        total = max(1, int(total_steps))
        warmup = max(1, int(round(total * max(0.0, min(1.0, float(self.settings.warmup_ratio))))))
        base = float(self.settings.learning_rate)
        if step <= warmup:
            return base * step / warmup
        progress = (step - warmup) / max(1, total - warmup)
        progress = min(1.0, max(0.0, progress))
        return base * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _sample_loss(self, sample: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        s = self.settings
        ids = sample["student_ids"].to(self.device)
        prompt_len = int(sample["student_prompt_len"])
        ans_ids = sample["answer_ids"].to(self.device)
        n = int(ans_ids.shape[0])
        is_generic = sample["kind"] == "generic"
        if is_generic:
            logits, delta_pen = self.student.forward_logits(ids, use_memory=True, capture_delta=True, keep_hooks=True)
        else:
            logits = self.student.forward_logits(ids, use_memory=True, capture_delta=False, keep_hooks=True)
            delta_pen = None
        start = max(0, prompt_len - 1)
        answer_logits = logits[0, start:start + n, :]
        if answer_logits.shape[0] < n:
            raise ValueError("not enough logits positions: have %d need %d" % (answer_logits.shape[0], n))
        t_idx = sample["teacher_indices"].to(self.device)
        t_val = sample["teacher_values"].to(self.device)
        if is_generic:
            kl = kl_topk_loss(answer_logits, t_idx, t_val, temperature=1.0)
            loss = float(s.generic_kl_weight) * kl
            pen_val = 0.0
            if delta_pen is not None:
                pen = delta_pen.float()
                loss = loss + float(s.delta_penalty_weight) * pen
                pen_val = float(pen.detach().cpu())
            return loss, {"loss": float(loss.detach().cpu()), "ce": 0.0, "kl": 0.0, "generic_kl": float(kl.detach().cpu()), "delta_penalty": pen_val}
        ce = F.cross_entropy(answer_logits.float(), ans_ids.to(answer_logits.device))
        kl = kl_topk_loss(answer_logits, t_idx, t_val, temperature=float(s.temperature))
        weight = float(sample.get("sample_weight", 1.0))
        loss = weight * (float(s.ce_weight) * ce + float(s.kl_weight) * kl)
        return loss, {"loss": float(loss.detach().cpu()), "ce": float(ce.detach().cpu()), "kl": float(kl.detach().cpu()), "generic_kl": 0.0, "delta_penalty": 0.0}

    def train(
        self,
        train_rows: Sequence[Mapping[str, Any]],
        heldout_rows: Sequence[Mapping[str, Any]] = (),
        *,
        output_path: str | Path,
        checkpoint_path: str | Path | None = None,
        version: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[E2EProgress], None] | None = None,
    ) -> E2ETrainOutcome:
        started = time.monotonic()
        s = self.settings
        out_path = Path(output_path)
        ckpt_path = Path(checkpoint_path) if checkpoint_path else out_path.with_name("e2e_checkpoint.safetensors")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        if not train_rows:
            raise ValueError("no training samples")
        resumed = False
        if s.resume and ckpt_path.exists():
            self.expert.load_safetensors(ckpt_path)
            resumed = True
        self.heldout_rows = [dict(r) for r in heldout_rows]
        self.train_samples = prepare_training_samples(
            self.student, self.tokenizer, train_rows, topk=int(s.topk), max_seq_len=int(s.max_seq_len),
        )
        torch.manual_seed(int(s.seed))
        random.seed(int(s.seed))
        optimizer = self._setup_optimizer()
        # Late-layer gradient checkpointing only activates in training mode
        # (model.eval() in freeze_base disables it).
        base_model = getattr(self.student, "model", None)
        if base_model is not None:
            base_model.train()
        eff_epochs = s.effective_epochs()
        total_steps = max(1, math.ceil(len(self.train_samples) / max(1, int(s.grad_accum))) * eff_epochs)
        best_acc = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        best_metrics: dict[str, Any] = {}
        epochs_run = 0
        stale = 0
        history: list[dict[str, Any]] = []
        last_metrics: dict[str, Any] = {}
        global_step = 0
        for epoch in range(1, eff_epochs + 1):
            if cancel_check and cancel_check():
                break
            epochs_run = epoch
            order = list(range(len(self.train_samples)))
            random.Random(int(s.seed) + epoch).shuffle(order)
            sums = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "generic_kl": 0.0, "delta_penalty": 0.0}
            count = 0
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            for pos, idx in enumerate(order):
                if cancel_check and cancel_check():
                    break
                sample = self.train_samples[idx]
                loss, m = self._sample_loss(sample)
                try:
                    (loss / max(1, int(s.grad_accum))).backward()
                finally:
                    # Memory hooks must stay attached through backward so
                    # gradient-checkpoint replay sees identical deltas.
                    self.student.hooks.detach()
                for key in sums:
                    sums[key] += float(m.get(key, 0.0))
                count += 1
                accum += 1
                if accum >= max(1, int(s.grad_accum)) or pos == len(order) - 1:
                    if s.max_grad_norm and s.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(self.expert.parameters(), float(s.max_grad_norm))
                    lr = self._lr_at(global_step + 1, total_steps)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    accum = 0
                if progress_callback is not None:
                    progress_callback(E2EProgress(
                        epoch=epoch, epochs=eff_epochs, step=pos + 1, total_steps=len(order),
                        loss=float(m["loss"]), ce=float(m["ce"]), kl=float(m["kl"]),
                        generic_kl=float(m["generic_kl"]), delta_penalty=float(m["delta_penalty"]),
                        lr=float(optimizer.param_groups[0]["lr"]), metrics=dict(m),
                    ))
            avg = {key: (sums[key] / max(1, count)) for key in sums}
            metrics: dict[str, Any] = {
                "loss": round(avg["loss"], 6), "ce": round(avg["ce"], 6), "kl": round(avg["kl"], 6),
                "generic_kl": round(avg["generic_kl"], 6), "delta_penalty": round(avg["delta_penalty"], 8),
                "epoch": epoch, "samples": len(self.train_samples),
                "learning_rate": float(s.learning_rate), "trainer": "e2e-v3",
            }
            if self.heldout_rows:
                if base_model is not None:
                    base_model.eval()
                try:
                    ev = evaluate_heldout(self.student, self.tokenizer, self.heldout_rows, max_new_tokens=int(s.max_new_tokens))
                finally:
                    if base_model is not None:
                        base_model.train()
                acc = float(ev["accuracy"])
                metrics["heldout_accuracy"] = round(acc, 4)
                metrics["heldout_correct"] = int(ev["correct"])
                metrics["heldout_total"] = int(ev["total"])
                if acc > best_acc:
                    best_acc = acc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.expert.state_dict().items()}
                    best_metrics = dict(metrics)
                    stale = 0
                else:
                    stale += 1
                if progress_callback is not None:
                    progress_callback(E2EProgress(
                        epoch=epoch, epochs=eff_epochs, step=len(order), total_steps=len(order),
                        loss=avg["loss"], ce=avg["ce"], kl=avg["kl"], generic_kl=avg["generic_kl"],
                        delta_penalty=avg["delta_penalty"], heldout_accuracy=acc,
                        lr=float(optimizer.param_groups[0]["lr"]), metrics=dict(metrics),
                    ))
                self.expert.save_trained(ckpt_path, version=version or s.version, base_model=s.base_model, epoch=epoch, metrics=metrics)
                if epoch >= int(s.min_epochs) and stale >= int(s.early_stop_patience):
                    history.append(metrics)
                    last_metrics = metrics
                    break
            else:
                self.expert.save_trained(ckpt_path, version=version or s.version, base_model=s.base_model, epoch=epoch, metrics=metrics)
            history.append(metrics)
            last_metrics = metrics
        if best_state is not None:
            with torch.no_grad():
                state = self.expert.state_dict()
                for name, value in best_state.items():
                    state[name].copy_(value.to(state[name].device))
            save_metrics = dict(best_metrics) if best_metrics else dict(last_metrics)
        else:
            save_metrics = dict(last_metrics)
        save_metrics["epochs_run"] = epochs_run
        save_metrics["resumed"] = resumed
        save_metrics["elapsed_s"] = round(time.monotonic() - started, 3)
        self.expert.save_trained(out_path, version=version or s.version, base_model=s.base_model, epoch=epochs_run, metrics=save_metrics)
        mf = load_memory_file(out_path)
        save_metrics["bytes"] = int(out_path.stat().st_size)
        save_metrics["layers"] = list(mf.layers)
        return E2ETrainOutcome(
            output=str(out_path.resolve()), checkpoint=str(ckpt_path.resolve()), metrics=save_metrics,
            epochs=eff_epochs, epochs_run=epochs_run, resumed=resumed,
            elapsed_s=round(time.monotonic() - started, 3), history=history,
        )


def post_train_eval_http(
    chat_fn: Any,
    heldout_rows: Sequence[Mapping[str, Any]],
    generic_rows: Sequence[Mapping[str, Any]] = (),
    *,
    threshold: float = 0.8,
    max_tokens: int = 128,
    judge: Callable[[str, str], bool] | None = None,
    memory_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Blind evaluation through Strata 8081 with moemem_context false."""
    judge_fn = judge or judge_answer
    details: list[dict[str, Any]] = []
    hit = 0
    for row in heldout_rows:
        query = str(row.get("query") or row.get("prompt") or "")
        try:
            got = chat_fn([{"role": "user", "content": query}], max_tokens=max_tokens, temperature=0.0, reasoning_effort="off", moemem_context=False)
            err = None
        except Exception as exc:
            got = ""
            err = str(exc)
        ok = judge_fn(got, str(row.get("answer") or ""))
        hit += int(ok)
        item = {"memory_id": row.get("memory_id"), "query": query, "generated": got, "reference": row.get("answer"), "correct": ok}
        if err:
            item["error"] = err
        details.append(item)
    total = len(heldout_rows)
    accuracy = (hit / total) if total else 0.0
    g_details: list[dict[str, Any]] = []
    g_hit = 0
    contaminated = False
    for row in generic_rows:
        query = str(row.get("query") or row.get("prompt") or "")
        try:
            got = chat_fn([{"role": "user", "content": query}], max_tokens=max_tokens, temperature=0.0, reasoning_effort="off", moemem_context=False)
            err = None
        except Exception as exc:
            got = ""
            err = str(exc)
        ok = judge_fn(got, str(row.get("answer") or ""))
        g_hit += int(ok)
        marker = augment.MEMORY_CONTEXT_MARKER in got
        leak = marker or any(str(term) and str(term) in got for term in memory_terms if len(str(term)) >= 4)
        contaminated = contaminated or leak
        item = {"query": query, "generated": got, "reference": row.get("answer"), "correct": ok, "leak": leak}
        if err:
            item["error"] = err
        g_details.append(item)
    g_total = len(generic_rows)
    generic_acc = (g_hit / g_total) if g_total else 1.0
    generic_ok = (not contaminated) and (g_total == 0 or generic_acc >= 0.5)
    passed = accuracy >= float(threshold) and generic_ok
    return {
        "ok": passed, "passed": passed, "heldout_accuracy": round(accuracy, 4),
        "heldout_correct": hit, "heldout_total": total, "threshold": float(threshold),
        "generic_accuracy": round(generic_acc, 4), "generic_total": g_total,
        "generic_ok": generic_ok, "contaminated": contaminated,
        "details": details, "generic_details": g_details,
    }


def _cmd_train(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir)
    train_rows = augment.read_jsonl(dataset_dir / (args.train_file or "train.jsonl"))
    heldout_path = dataset_dir / "heldout_val.jsonl"
    heldout_rows = augment.read_jsonl(heldout_path) if heldout_path.exists() else []
    if args.limit:
        train_rows = train_rows[: int(args.limit)]
    settings = E2ETrainSettings(
        epochs=int(args.epochs), max_epochs=int(args.max_epochs),
        learning_rate=float(args.learning_rate), rank=int(args.rank), layers=str(args.layers),
        max_grad_norm=float(args.max_grad_norm), grad_accum=int(args.grad_accum),
        base_model=args.base_model or args.model_path, model_path=args.model_path,
        device_map=args.device_map, load_in_4bit=not args.no_4bit,
        version=args.version, resume=bool(args.resume), seed=int(args.seed),
        max_new_tokens=int(args.max_new_tokens),
    )
    student, tokenizer, config = build_e2e_model(
        args.model_path, layers=settings.layers, rank=settings.rank,
        base_model=args.base_model or args.model_path, version=args.version,
        device_map=args.device_map, load_in_4bit=settings.load_in_4bit, gate_b_init=settings.gate_b_init,
    )
    trainer = E2ETrainer(student, tokenizer, settings)
    def on_progress(p: E2EProgress) -> None:
        print(json.dumps({"type": "progress", "phase": "train", "epoch": p.epoch, "epochs": p.epochs, "loss": p.loss, "heldout_accuracy": p.heldout_accuracy}, ensure_ascii=False), file=sys.stderr)
    outcome = trainer.train(
        train_rows, heldout_rows, output_path=args.output,
        checkpoint_path=args.checkpoint or str(Path(args.output).with_suffix(".checkpoint.safetensors")),
        version=args.version, progress_callback=on_progress,
    )
    result = {"ok": True, "output": outcome.output, "checkpoint": outcome.checkpoint, "metrics": outcome.metrics, "epochs": outcome.epochs, "epochs_run": outcome.epochs_run, "resumed": outcome.resumed, "elapsed_s": outcome.elapsed_s, "layers": config.layers_range(), "rank": config.rank}
    if args.result:
        Path(args.result).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir)
    heldout_path = dataset_dir / (args.heldout_file or "heldout_val.jsonl")
    generic_path = dataset_dir / (args.generic_file or "generic_train.jsonl")
    heldout_rows = augment.read_jsonl(heldout_path) if heldout_path.exists() else []
    generic_rows = augment.read_jsonl(generic_path) if generic_path.exists() else []
    if args.generic_limit and generic_rows:
        generic_rows = generic_rows[: int(args.generic_limit)]
    chat_fn = augment.make_http_chat_fn(args.base_url, args.api_key, model=args.model)
    memory_terms = [t for t in args.memory_terms.split("|") if t] if args.memory_terms else []
    result = post_train_eval_http(
        chat_fn, heldout_rows, generic_rows, threshold=float(args.threshold),
        max_tokens=int(args.max_tokens), memory_terms=memory_terms,
    )
    if args.result:
        Path(args.result).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m moemem_trainer.e2e_train", description="MoEMem v3 end-to-end distillation trainer")
    sub = parser.add_subparsers(dest="command")
    pt = sub.add_parser("train")
    pt.add_argument("--dataset-dir", required=True)
    pt.add_argument("--model-path", required=True)
    pt.add_argument("--base-model", default="")
    pt.add_argument("--output", required=True)
    pt.add_argument("--checkpoint", default="")
    pt.add_argument("--result", default="")
    pt.add_argument("--layers", default="20-35")
    pt.add_argument("--rank", type=int, default=256)
    pt.add_argument("--epochs", type=int, default=8)
    pt.add_argument("--max-epochs", type=int, default=8)
    pt.add_argument("--learning-rate", type=float, default=5e-4)
    pt.add_argument("--max-grad-norm", type=float, default=1.0)
    pt.add_argument("--grad-accum", type=int, default=8)
    pt.add_argument("--device-map", default="balanced")
    pt.add_argument("--no-4bit", action="store_true")
    pt.add_argument("--version", default="v1")
    pt.add_argument("--resume", action="store_true")
    pt.add_argument("--seed", type=int, default=1234)
    pt.add_argument("--limit", type=int, default=0)
    pt.add_argument("--train-file", default="")
    pt.add_argument("--max-new-tokens", type=int, default=64)
    pt.set_defaults(func=_cmd_train)
    pe = sub.add_parser("eval")
    pe.add_argument("--dataset-dir", required=True)
    pe.add_argument("--base-url", default="http://127.0.0.1:8081")
    pe.add_argument("--api-key", default="")
    pe.add_argument("--model", default="")
    pe.add_argument("--threshold", type=float, default=0.8)
    pe.add_argument("--max-tokens", type=int, default=128)
    pe.add_argument("--generic-limit", type=int, default=10)
    pe.add_argument("--heldout-file", default="")
    pe.add_argument("--generic-file", default="")
    pe.add_argument("--memory-terms", default="")
    pe.add_argument("--result", default="")
    pe.set_defaults(func=_cmd_eval)
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
