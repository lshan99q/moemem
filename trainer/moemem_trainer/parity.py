"""WP-1 parity gate: PyTorch memory expert vs Strata 8081 MEMLOAD."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import net
from .e2e_model import E2EMemoryExpert
from .e2e_train import build_chat_prompt_ids
from .model import MemoryExpertConfig
from .weights import parse_layers

PARITY_PROMPTS = [
    "我早上一般几点起床？",
    "我最喜欢喝什么？",
    "我的猫叫什么名字？",
]
DEFAULT_TOP_K = 20
DEFAULT_COMPARE_PT_K = 32
DEFAULT_COSINE_THRESHOLD = 0.70
DEFAULT_TOP5_THRESHOLD = 0.60
DEFAULT_TOP10_THRESHOLD = 0.80
DEFAULT_SKIP_THRESHOLD = 0.0


def normalize_token(text: str) -> str:
    value = str(text or "").strip()
    if not value:
        return value
    return value.replace("Ġ", " ").replace("▁", " ").strip()


def make_probe_expert(
    layers: Any = "20-35",
    rank: int = 64,
    hidden: int = 2048,
    *,
    seed: int = 1234,
    scale: float = 0.02,
    device: str = "cpu",
) -> E2EMemoryExpert:
    cfg = MemoryExpertConfig(
        layers=parse_layers(layers), rank=int(rank), hidden=int(hidden),
        base_model="parity-probe", version="parity",
    )
    expert = E2EMemoryExpert(cfg).to(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        expert.up.copy_(torch.randn(expert.up.shape, generator=gen) * float(scale))
        expert.down.copy_(torch.randn(expert.down.shape, generator=gen) * float(scale))
        expert.gate_w.copy_(torch.randn(expert.gate_w.shape, generator=gen) * float(scale))
        expert.gate_b.zero_()
    return expert


def make_zero_expert(layers: Any = "20-35", rank: int = 64, hidden: int = 2048) -> E2EMemoryExpert:
    cfg = MemoryExpertConfig(
        layers=parse_layers(layers), rank=int(rank), hidden=int(hidden),
        base_model="parity-probe", version="parity",
    )
    expert = E2EMemoryExpert(cfg)
    with torch.no_grad():
        for p in expert.parameters():
            p.zero_()
    return expert


def save_probe(path: str | Path, expert: E2EMemoryExpert) -> Path:
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    expert.save_trained(
        out, version="parity", base_model="parity-probe", epoch=0,
        metrics={"probe": True},
    )
    return out


def write_zero_probe(path: str | Path, *, layers: Any = "20-35", rank: int = 64, hidden: int = 2048) -> Path:
    return save_probe(path, make_zero_expert(layers=layers, rank=rank, hidden=hidden))


def _log_softmax_map(logits: torch.Tensor, tokenizer: Any, k: int) -> dict[str, float]:
    flat = logits.float().reshape(-1)
    logp = F.log_softmax(flat, dim=-1)
    _vals, idx = torch.topk(flat, k=min(int(k), int(flat.numel())))
    out: dict[str, float] = {}
    for vid in idx.tolist():
        piece = tokenizer.decode([int(vid)], skip_special_tokens=False)
        key = normalize_token(piece) or f"id:{int(vid)}"
        val = float(logp[int(vid)])
        if key not in out or val > out[key]:
            out[key] = val
    return out


def pytorch_next_logprobs(student: Any, tokenizer: Any, prompt: str, *, use_memory: bool, topk: int = DEFAULT_COMPARE_PT_K) -> dict[str, float]:
    ids = build_chat_prompt_ids(tokenizer, [{"role": "user", "content": prompt}])
    inp = torch.tensor([ids], dtype=torch.long, device=student.device)
    with torch.no_grad():
        logits = student.forward_logits(inp, use_memory=bool(use_memory))
    if isinstance(logits, tuple):
        logits = logits[0]
    return _log_softmax_map(logits[0, -1, :], tokenizer, topk)


def _truncate_logprobs(mapping: Mapping[str, float], topk: int | None) -> dict[str, float]:
    if topk is None:
        return {str(k): float(v) for k, v in mapping.items()}
    ranked = sorted(mapping.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))
    return {str(k): float(v) for k, v in ranked[: max(0, int(topk))]}


def _delta_map(base: Mapping[str, float], probe: Mapping[str, float], *, topk: int | None = None) -> dict[str, float]:
    """Log-probability change of every token observed in BOTH base and probe top-k.

    Tokens missing from one side are censored, not a -30 logprob: inventing a value for
    a token that only entered the probe's top-k would turn every newly surfaced token
    into a huge spurious delta and dominate cosine / overlap metrics.
    """
    base_cut = _truncate_logprobs(base, topk)
    probe_cut = _truncate_logprobs(probe, topk)
    keys = set(base_cut) & set(probe_cut)
    return {key: float(probe_cut[key]) - float(base_cut[key]) for key in sorted(keys)}


def pytorch_deltas(student: Any, tokenizer: Any, prompts: Sequence[str] = PARITY_PROMPTS, *, topk: int = DEFAULT_COMPARE_PT_K, delta_topk: int | None = None) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for prompt in prompts:
        base = pytorch_next_logprobs(student, tokenizer, prompt, use_memory=False, topk=topk)
        probe = pytorch_next_logprobs(student, tokenizer, prompt, use_memory=True, topk=topk)
        out.append(_delta_map(base, probe, topk=topk if delta_topk is None else delta_topk))
    return out


def parse_top_logprobs(response: Mapping[str, Any]) -> dict[str, float]:
    choices = response.get("choices") if isinstance(response, Mapping) else None
    if not isinstance(choices, list) or not choices:
        raise ValueError("response has no choices")
    choice = choices[0] or {}
    logprobs = choice.get("logprobs") or {}
    content = logprobs.get("content") if isinstance(logprobs, Mapping) else None
    if isinstance(content, list) and content:
        first = content[0] or {}
        top = first.get("top_logprobs") or []
        out: dict[str, float] = {}
        for item in top:
            if not isinstance(item, Mapping):
                continue
            key = normalize_token(str(item.get("token", "")))
            if key:
                out[key] = float(item.get("logprob", 0.0))
        if out:
            return out
    if isinstance(logprobs, Mapping) and isinstance(logprobs.get("top_logprobs"), list):
        out = {}
        for item in logprobs["top_logprobs"]:
            if isinstance(item, Mapping):
                key = normalize_token(str(item.get("token", "")))
                if key:
                    out[key] = float(item.get("logprob", 0.0))
        return out
    raise ValueError("response carries no top_logprobs")


def strata_next_logprobs(chat_fn: Callable[..., Any], prompt: str, *, topk: int = DEFAULT_TOP_K) -> dict[str, float]:
    response = chat_fn(
        [{"role": "user", "content": prompt}],
        max_tokens=1, temperature=0.0, reasoning_effort="off",
        moemem_context=False, logprobs=True, top_logprobs=int(topk),
    )
    if not isinstance(response, Mapping):
        raise ValueError("Strata chat fn must return the raw response mapping")
    return parse_top_logprobs(response)


def make_http_chat_fn(base_url: str, api_key: str = "", *, model: str = "", timeout: float = 120.0) -> Callable[..., Mapping[str, Any]]:
    def chat(messages: Sequence[Mapping[str, Any]], **options: Any) -> Mapping[str, Any]:
        payload: dict[str, Any] = {
            "messages": [dict(m) for m in messages],
            "max_tokens": int(options.pop("max_tokens", 1)),
            "temperature": float(options.pop("temperature", 0.0)),
            "reasoning_effort": options.pop("reasoning_effort", "off"),
            "moemem_context": bool(options.pop("moemem_context", False)),
            "logprobs": bool(options.pop("logprobs", True)),
            "top_logprobs": int(options.pop("top_logprobs", DEFAULT_TOP_K)),
            "stream": False,
        }
        if model:
            payload["model"] = model
        payload.update(options)
        url = net.url_join(base_url, "/v1/chat/completions")
        resp = net.http_request("POST", url, payload, api_key=api_key, timeout=timeout)
        if getattr(resp, "status", 0) < 200 or getattr(resp, "status", 0) >= 300:
            raise RuntimeError("Strata logprobs request failed: " + str(resp.error_message()))
        return resp.json()
    return chat


def make_http_reload_fn(base_url: str, api_key: str = "", *, timeout: float = 30.0) -> Callable[[Path], Any]:
    def reload(path: str | Path) -> Any:
        url = net.url_join(base_url, "/v1/memory/reload")
        resp = net.http_request("POST", url, {"path": str(Path(path).resolve())}, api_key=api_key, timeout=timeout)
        if getattr(resp, "status", 0) < 200 or getattr(resp, "status", 0) >= 300:
            raise RuntimeError("Strata memory reload failed: " + str(resp.error_message()))
        return resp.json()
    return reload


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _top(delta: Mapping[str, float], k: int) -> list[str]:
    ranked = sorted(delta.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    return [key for key, _ in ranked[:k]]


def compare_deltas(
    pt_delta: Mapping[str, float],
    strata_delta: Mapping[str, float],
    *,
    threshold: float = DEFAULT_COSINE_THRESHOLD,
    top5_threshold: float = DEFAULT_TOP5_THRESHOLD,
    top10_threshold: float = DEFAULT_TOP10_THRESHOLD,
) -> dict[str, Any]:
    pt_delta = {str(k): float(v) for k, v in pt_delta.items()}
    strata_delta = {str(k): float(v) for k, v in strata_delta.items()}
    common = set(pt_delta) & set(strata_delta)
    keys = sorted(set(pt_delta) | set(strata_delta))
    va = [pt_delta.get(k, 0.0) for k in keys]
    vb = [strata_delta.get(k, 0.0) for k in keys]
    cosine = _cosine(va, vb)
    top5_pt, top5_st = _top(pt_delta, 5), _top(strata_delta, 5)
    top5_overlap = len(set(top5_pt) & set(top5_st)) / 5.0
    top10_pt, top10_st = _top(pt_delta, 10), _top(strata_delta, 10)
    top10_overlap = len(set(top10_pt) & set(top10_st)) / 10.0
    passed = bool(cosine >= float(threshold) or top5_overlap >= float(top5_threshold))
    return {
        "cosine": round(cosine, 6),
        "common_tokens": len(common),
        "top5_overlap": round(top5_overlap, 4),
        "top10_overlap": round(top10_overlap, 4),
        "passed": passed,
        "top5_pt": sorted(top5_pt),
        "top5_strata": sorted(top5_st),
        "thresholds": {"cosine": float(threshold), "top5": float(top5_threshold), "top10": float(top10_threshold)},
    }


def summarize_parity(
    comparisons: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_COSINE_THRESHOLD,
    top5_threshold: float = DEFAULT_TOP5_THRESHOLD,
    top10_threshold: float = DEFAULT_TOP10_THRESHOLD,
) -> dict[str, Any]:
    n = max(1, len(comparisons))
    mean_cos = sum(float(c.get("cosine", 0.0)) for c in comparisons) / n
    mean_top5 = sum(float(c.get("top5_overlap", 0.0)) for c in comparisons) / n
    mean_top10 = sum(float(c.get("top10_overlap", 0.0)) for c in comparisons) / n
    passed = bool((mean_cos >= float(threshold) or mean_top5 >= float(top5_threshold)) and mean_top10 >= float(top10_threshold))
    return {
        "passed": passed,
        "mean_cosine": round(mean_cos, 6),
        "mean_top5_overlap": round(mean_top5, 4),
        "mean_top10_overlap": round(mean_top10, 4),
        "thresholds": {"cosine": float(threshold), "top5": float(top5_threshold), "top10": float(top10_threshold)},
    }


def run_parity(
    *,
    prompts: Sequence[str] = PARITY_PROMPTS,
    probe: Path | None = None,
    zero_probe: Path | None = None,
    layers: Any = "20-35",
    rank: int = 64,
    hidden: int = 2048,
    seed: int = 1234,
    strata_chat_fn: Callable[..., Any] | None = None,
    strata_reload_fn: Callable[[Path], Any] | None = None,
    student: Any = None,
    tokenizer: Any = None,
    pt_deltas: Sequence[Mapping[str, float]] | None = None,
    strata_deltas: Sequence[Mapping[str, float]] | None = None,
    topk: int = DEFAULT_TOP_K,
    pt_topk: int = DEFAULT_COMPARE_PT_K,
    threshold: float = DEFAULT_COSINE_THRESHOLD,
    top5_threshold: float = DEFAULT_TOP5_THRESHOLD,
    top10_threshold: float = DEFAULT_TOP10_THRESHOLD,
    skip_threshold: float = DEFAULT_SKIP_THRESHOLD,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    progress = on_progress or (lambda _msg: None)
    if float(skip_threshold) != 0.0:
        return {"passed": False, "error": "memory_skip_threshold must be 0.0 for the v3 parity gate", "skip_threshold": float(skip_threshold)}
    prompt_list = list(prompts)
    if not prompt_list:
        return {"passed": False, "error": "at least one parity prompt is required"}
    if probe is None:
        probe = Path.cwd() / "parity_probe.safetensors"
    probe = Path(probe).resolve()
    if not probe.exists():
        expert = make_probe_expert(layers=layers, rank=rank, hidden=hidden, seed=seed)
        save_probe(probe, expert)
    if zero_probe is None:
        zero_probe = probe.with_name("parity_zero.safetensors")
    zero_probe = Path(zero_probe).resolve()
    if not zero_probe.exists():
        write_zero_probe(zero_probe, layers=layers, rank=rank, hidden=hidden)
    if strata_deltas is None:
        if strata_chat_fn is None or strata_reload_fn is None:
            return {"passed": False, "error": "strata_chat_fn and strata_reload_fn are required"}
        progress("reloading zero probe")
        strata_reload_fn(zero_probe)
        base = [strata_next_logprobs(strata_chat_fn, p, topk=topk) for p in prompt_list]
        progress("reloading nonzero probe")
        strata_reload_fn(probe)
        after = [strata_next_logprobs(strata_chat_fn, p, topk=topk) for p in prompt_list]
        strata_maps = [_delta_map(a, b, topk=topk) for a, b in zip(base, after)]
    else:
        strata_maps = [dict(x) for x in strata_deltas]
    if pt_deltas is None:
        if student is None or tokenizer is None:
            return {"passed": False, "error": "student and tokenizer (or pt_deltas) are required"}
        loader = getattr(getattr(student, "expert", None), "load_safetensors", None)
        if callable(loader):
            progress("loading probe into PyTorch expert")
            loader(probe, strict_config=True)
        progress("computing PyTorch probe deltas")
        pt_maps = pytorch_deltas(student, tokenizer, prompt_list, topk=pt_topk, delta_topk=topk)
    else:
        pt_maps = [dict(x) for x in pt_deltas]
    if len(pt_maps) != len(strata_maps) or len(pt_maps) != len(prompt_list):
        return {"passed": False, "error": "probe delta count does not match prompts"}
    details: list[dict[str, Any]] = []
    for prompt, pa, sa in zip(prompt_list, pt_maps, strata_maps):
        item = compare_deltas(pa, sa, threshold=threshold, top5_threshold=top5_threshold, top10_threshold=top10_threshold)
        item["prompt"] = prompt
        details.append(item)
    summary = summarize_parity(details, threshold=threshold, top5_threshold=top5_threshold, top10_threshold=top10_threshold)
    return {
        "passed": bool(summary["passed"]),
        "summary": summary,
        "details": details,
        "skip_threshold": float(skip_threshold),
        "probe": str(probe),
        "zero_probe": str(zero_probe),
        "layers": str(layers),
        "rank": int(rank),
        "hidden": int(hidden),
        "prompts": prompt_list,
    }


def format_report(result: Mapping[str, Any]) -> str:
    lines = ["=== MoEMem v3 Parity Gate ===", f"passed: {bool(result.get('passed'))}"]
    if result.get("error"):
        lines.append("error: " + str(result["error"]))
    summary = result.get("summary") or {}
    if summary:
        lines.append("mean_cosine={} mean_top5={} mean_top10={}".format(summary.get("mean_cosine"), summary.get("mean_top5_overlap"), summary.get("mean_top10_overlap")))
    for item in result.get("details", []) or []:
        if isinstance(item, Mapping):
            lines.append("- {}: cosine={} top5={} top10={} passed={}".format(item.get("prompt"), item.get("cosine"), item.get("top5_overlap"), item.get("top10_overlap"), item.get("passed")))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m moemem_trainer.parity", description="MoEMem v3 parity gate")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--probe", default="parity_probe.safetensors")
    parser.add_argument("--zero-probe", default="")
    parser.add_argument("--layers", default="20-35")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--threshold", type=float, default=DEFAULT_COSINE_THRESHOLD)
    parser.add_argument("--top5-threshold", type=float, default=DEFAULT_TOP5_THRESHOLD)
    parser.add_argument("--top10-threshold", type=float, default=DEFAULT_TOP10_THRESHOLD)
    parser.add_argument("--skip-threshold", type=float, default=DEFAULT_SKIP_THRESHOLD)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    probe = Path(args.probe)
    if not probe.exists():
        expert = make_probe_expert(layers=args.layers, rank=args.rank, hidden=args.hidden)
        save_probe(probe, expert)
    zero = Path(args.zero_probe) if args.zero_probe else probe.with_name("parity_zero.safetensors")
    if not zero.exists():
        write_zero_probe(zero, layers=args.layers, rank=args.rank, hidden=args.hidden)
    from .e2e_model import build_e2e_model
    student, tokenizer, _config = build_e2e_model(args.model_path, layers=args.layers, rank=args.rank, device_map="auto")
    chat_fn = make_http_chat_fn(args.base_url, args.api_key, model=args.model)
    reload_fn = make_http_reload_fn(args.base_url, args.api_key)
    result = run_parity(
        probe=probe, zero_probe=zero, layers=args.layers, rank=args.rank, hidden=args.hidden,
        strata_chat_fn=chat_fn, strata_reload_fn=reload_fn,
        student=student, tokenizer=tokenizer,
        topk=args.topk, threshold=args.threshold, top5_threshold=args.top5_threshold,
        top10_threshold=args.top10_threshold, skip_threshold=args.skip_threshold,
        on_progress=lambda msg: print("[parity] " + msg, file=sys.stderr),
    )
    print(format_report(result))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if result.get("passed") else 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
