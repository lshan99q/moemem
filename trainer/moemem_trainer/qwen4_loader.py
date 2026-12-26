"""Custom Qwen4 4-bit loader for MoEMem V3 real-machine training.

The official BF16 checkpoint is 113.65 GB: 20.48B-param PLE embedding (41 GB)
plus 33B-param 3D MoE expert stacks (66 GB).  Transformers 5.27/bitsandbytes
does not quantize the 3D expert Parameters and the LLM loader would torch.cat
128 PLE shards on CPU (~82 GB peak).  This module:
  * builds/attaches the merged PLE table as a read-only CPU mmap tensor;
  * quantizes each expert independently to bitsandbytes NF4 (per-expert
    linear4bit-compatible quantized matmuls);
  * loads all remaining weights in FP16 onto a contiguous layer split;
  * dispatches with accelerate AlignDevicesHooks.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _log(msg: str) -> None:
    print(f"[qwen4-loader] {msg}", file=sys.stderr, flush=True)


def default_ple_raw_path(model_path: str) -> str:
    env = os.environ.get("MOEMEM_QWEN4_PLE_RAW")
    if env:
        return env
    p = Path(model_path).expanduser().absolute()
    return str(p.parent / (p.name + "-aux") / "ngram_embedding.bf16")


def _read_safetensors_header(path: str) -> tuple[dict[str, Any], int, int]:
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise RuntimeError(f"incomplete safetensors header: {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise RuntimeError(f"incomplete safetensors header: {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    header.pop("__metadata__", None)
    return header, 8 + header_len, os.path.getsize(path)


def build_ple_raw(model_path: str, out_path: str | None = None) -> str:
    """Concatenate the 128 official PLE shard tensors into one raw BF16 file."""
    model_path = str(Path(model_path).expanduser().absolute())
    out_path = out_path or default_ple_raw_path(model_path)
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        index_path = os.path.join(model_path, "diffusion_pytorch_model.safetensors.index.json")
    index = json.load(open(index_path, "r", encoding="utf-8"))
    weight_map = index["weight_map"]
    shards: dict[int, tuple[str, str]] = {}
    for key, filename in weight_map.items():
        m = re.search(r"ngram_embedding\.shard_(\d+)\.weight$", key)
        if m:
            shards[int(m.group(1))] = (key, filename)
    if not shards:
        raise ValueError("checkpoint has no PLE ngram_embedding.shard_* keys")
    got = sorted(shards)
    if got != list(range(len(got))):
        raise ValueError(f"PLE shard indices are not contiguous from 0: {got[:5]}...")
    expected_bytes = 0
    plan = []
    header_cache: dict[str, tuple[dict[str, Any], int, int]] = {}
    for idx in got:
        key, filename = shards[idx]
        path = os.path.join(model_path, filename)
        if filename not in header_cache:
            header_cache[filename] = _read_safetensors_header(path)
        header, data_start, file_size = header_cache[filename]
        meta = header.get(key)
        if meta is None:
            raise KeyError(f"{key} missing from {filename}")
        if meta["dtype"] != "BF16":
            raise ValueError(f"{key} dtype {meta["dtype"]} != BF16")
        shape = meta["shape"]
        begin, end = meta["data_offsets"]
        nbytes = end - begin
        if nbytes != int(torch.Size(shape).numel()) * 2:
            raise ValueError(f"{key}: byte span {nbytes} does not match shape {shape}")
        if data_start + end > file_size:
            raise RuntimeError(f"incomplete safetensors file for {filename}: need {data_start + end}, have {file_size}")
        expected_bytes += nbytes
        plan.append((path, data_start + begin, nbytes, key))
    if os.path.isfile(out_path) and os.path.getsize(out_path) == expected_bytes:
        _log(f"PLE raw cache already complete: {out_path} ({expected_bytes / 1e9:.2f} GB)")
        return out_path
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = out_path + ".tmp"
    t0 = time.time()
    written = 0
    with open(tmp, "wb") as dst:
        for path, offset, nbytes, key in plan:
            with open(path, "rb") as src:
                src.seek(offset)
                left = nbytes
                while left > 0:
                    chunk = src.read(min(left, 64 * 1024 * 1024))
                    if not chunk:
                        raise RuntimeError(f"short read while merging {key} from {path}")
                    dst.write(chunk)
                    left -= len(chunk)
            written += nbytes
            if written % (4 * 1024**3) < nbytes or written == expected_bytes:
                _log(f"PLE raw: {written / 1e9:.1f}/{expected_bytes / 1e9:.1f} GB ({time.time() - t0:.1f}s)")
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(tmp, out_path)
    _log(f"PLE raw built: {out_path} ({written / 1e9:.2f} GB in {time.time() - t0:.1f}s)")
    return out_path


class QuantizedQwen4Experts(nn.Module):
    """Per-expert bitsandbytes NF4 quantized replacement for Qwen4MoeTextExperts.

    The quantized weights and QuantState objects are intentionally kept as plain
    attributes (not Parameters/buffers) so accelerate dispatch hooks and
    ``.to()`` never move or cast them; they are placed directly on the target
    device at construction time.
    """

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int, act_fn: Any = None):
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.act_fn = act_fn if callable(act_fn) else F.silu
        self.gate_up_weights: list[torch.Tensor] = []
        self.gate_up_states: list[Any] = []
        self.down_weights: list[torch.Tensor] = []
        self.down_states: list[Any] = []

    @property
    def device(self) -> torch.device:
        if self.gate_up_weights:
            return self.gate_up_weights[0].device
        return torch.device("cpu")

    def add_expert(self, gate_up: torch.Tensor, down: torch.Tensor, device: torch.device | str) -> None:
        import bitsandbytes as bnb

        gu = gate_up.to(device=device, dtype=torch.float16).contiguous()
        q_gu, st_gu = bnb.functional.quantize_4bit(
            gu, blocksize=64, compress_statistics=True, quant_type="nf4"
        )
        del gu
        dn = down.to(device=device, dtype=torch.float16).contiguous()
        q_dn, st_dn = bnb.functional.quantize_4bit(
            dn, blocksize=64, compress_statistics=True, quant_type="nf4"
        )
        del dn
        self.gate_up_weights.append(q_gu.detach().contiguous())
        self.gate_up_states.append(st_gu)
        self.down_weights.append(q_dn.detach().contiguous())
        self.down_states.append(st_dn)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        import bitsandbytes as bnb

        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = int(expert_idx.item())
            if e >= self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gate_up = bnb.matmul_4bit(current_state, self.gate_up_weights[e], quant_state=self.gate_up_states[e])
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = bnb.matmul_4bit(
                current_hidden_states, self.down_weights[e], quant_state=self.down_states[e]
            )
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


_OFFICIAL_PREFIX = "model.language_model."


def _map_checkpoint_key(key: str) -> str | None:
    if ".ngram_embedding.shard_" in key:
        return None
    if key.startswith("model.visual."):
        return None
    if key.startswith("mtp."):
        return None
    if key == "lm_head.weight":
        return key
    if key.startswith(_OFFICIAL_PREFIX):
        return "model." + key[len(_OFFICIAL_PREFIX):]
    return None


def _assign_devices(num_layers: int, device_count: int, mode: str = "balanced") -> list[int]:
    if device_count <= 0:
        raise RuntimeError("no CUDA devices available for Qwen4 4-bit loading")
    if device_count == 1:
        return [0] * num_layers
    chunks = []
    base, rem = divmod(num_layers, device_count)
    dev = 0
    for d in range(device_count):
        n = base + (1 if d < rem else 0)
        chunks.extend([d] * n)
    return chunks


def _device_for_layer(name: str, layer_devices: list[int], embed_dev: int, last_dev: int) -> int:
    m = re.match(r"model\.layers\.(\d+)\.", name)
    if m:
        return layer_devices[int(m.group(1))]
    if name.startswith("model.embed_tokens") or name.startswith("model.rotary_emb"):
        return embed_dev
    if name.startswith("model.hyper_connection_mixer") or name.startswith("lm_head"):
        return last_dev
    return embed_dev


def load_qwen4_4bit_base(
    model_path: str,
    *,
    ple_raw_path: str | None = None,
    device_map: str | dict[str, Any] = "balanced",
    compute_dtype: torch.dtype = torch.float16,
    verbose: bool = True,
):
    """Load official Qwen4 BF16 checkpoint with quantized experts + CPU PLE mmap."""
    from accelerate import dispatch_model, init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    model_path = str(Path(model_path).expanduser().absolute())
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    from .chat_template import ensure_chat_template
    ensure_chat_template(tokenizer, model_path)
    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    if getattr(cfg, "model_type", "") != "qwen4_moe":
        raise ValueError(f"load_qwen4_4bit_base expects model_type qwen4_moe, got {getattr(cfg, 'model_type', None)}")
    text_cfg = getattr(cfg, "text_config", cfg)
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        raise FileNotFoundError(f"missing sharded index: {index_path}")
    index = json.load(open(index_path, "r", encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    needed_files = sorted(set(weight_map.values()))
    files: dict[str, Any] = {}
    for filename in needed_files:
        path = os.path.join(model_path, filename)
        if not os.path.isfile(path):
            raise RuntimeError(f"missing checkpoint shard {filename}")
        try:
            files[filename] = safe_open(path, framework="pt", device="cpu")
        except Exception as exc:
            raise RuntimeError(f"incomplete/corrupt checkpoint shard {filename}: {exc}") from exc
    if verbose:
        _log(f"opened {len(files)} shards, instantiating meta skeleton")

    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise RuntimeError(f"unexpected skeleton class {type(model).__name__}")
    decoder_layers = model.model.layers
    num_layers = len(decoder_layers)
    if isinstance(device_map, str):
        n_gpu = torch.cuda.device_count()
        if device_map.startswith("cuda:"):
            dev_idx = int(device_map.split(":", 1)[1])
            if dev_idx < 0 or dev_idx >= n_gpu:
                raise ValueError(f"invalid device_map {device_map!r} for {n_gpu} CUDA devices")
            layer_devices = [dev_idx] * num_layers
        else:
            layer_devices = _assign_devices(num_layers, n_gpu)
    elif isinstance(device_map, dict):
        layer_devices = []
        for i in range(num_layers):
            val = device_map.get(f"model.layers.{i}", device_map.get("model.layers", 0))
            if isinstance(val, str):
                val = int(val.replace("cuda:", "")) if val.startswith("cuda:") else int(val)
            layer_devices.append(int(val))
    else:
        raise TypeError(f"unsupported device_map: {device_map!r}")
    embed_dev = layer_devices[0]
    last_dev = layer_devices[-1]
    if verbose:
        _log(f"layer device split: {num_layers} layers -> " + ", ".join(f"cuda:{d}" for d in sorted(set(layer_devices))))

    # 1) Load all ordinary parameters shard-by-shard (skip experts/PLE/visual/MTP).
    loaded_non_expert = 0
    for key in sorted(weight_map):
        target = _map_checkpoint_key(key)
        if target is None:
            continue
        if ".mlp.experts." in target:
            continue
        filename = weight_map[key]
        tensor = files[filename].get_tensor(key)
        dev = _device_for_layer(target, layer_devices, embed_dev, last_dev)
        set_module_tensor_to_device(model, target, torch.device(f"cuda:{dev}"), value=tensor, dtype=compute_dtype)
        loaded_non_expert += 1
        if verbose and loaded_non_expert % 100 == 0:
            _log(f"loaded {loaded_non_expert} non-expert tensors ({time.time() - t_start:.1f}s)")
    if verbose:
        _log(f"non-expert load done: {loaded_non_expert} tensors ({time.time() - t_start:.1f}s)")

    # 2) Replace each layer experts module with per-expert NF4 quantized module.
    hidden_size = int(text_cfg.hidden_size)
    intermediate_size = getattr(text_cfg, "moe_intermediate_size", None) or getattr(text_cfg, "intermediate_size")
    num_experts = int(getattr(text_cfg, "num_experts", 0))
    total_quant = 0
    for i in range(num_layers):
        layer = decoder_layers[i]
        old = layer.mlp.experts
        act_fn = getattr(old, "act_fn", None)
        gu_key = f"{_OFFICIAL_PREFIX}layers.{i}.mlp.experts.gate_up_proj"
        dn_key = f"{_OFFICIAL_PREFIX}layers.{i}.mlp.experts.down_proj"
        if gu_key not in weight_map or dn_key not in weight_map:
            raise KeyError(f"missing expert weights for layer {i}")
        gu_slice = files[weight_map[gu_key]].get_slice(gu_key)
        dn_slice = files[weight_map[dn_key]].get_slice(dn_key)
        gu_shape = list(gu_slice.get_shape())
        dn_shape = list(dn_slice.get_shape())
        e_count = int(gu_shape[0])
        if num_experts and e_count != num_experts:
            raise ValueError(f"layer {i}: checkpoint has {e_count} experts, config {num_experts}")
        act = act_fn if callable(act_fn) else F.silu
        q_experts = QuantizedQwen4Experts(e_count, gu_shape[-1], dn_shape[-1], act_fn=act)
        dev = torch.device(f"cuda:{layer_devices[i]}")
        t0 = time.time()
        for e in range(e_count):
            q_experts.add_expert(gu_slice[e], dn_slice[e], device=dev)
        layer.mlp.experts = q_experts
        total_quant += e_count
        if verbose:
            _log(f"quantized layer {i} experts ({e_count}) on {dev} in {time.time() - t0:.1f}s; total {total_quant} ({time.time() - t_start:.1f}s)")
        del old

    # 3) Attach PLE merged CPU mmap table and hook dtype cast to fp16.
    raw_path = ple_raw_path or default_ple_raw_path(model_path)
    if not os.path.isfile(raw_path) or os.path.getsize(raw_path) == 0:
        if verbose:
            _log(f"PLE raw missing at {raw_path}; building from shards")
        raw_path = build_ple_raw(model_path, raw_path)
    ple_layer = None
    for i, layer in enumerate(decoder_layers):
        if getattr(layer, "ple", None) is not None:
            ple_layer = layer
            break
    if ple_layer is None:
        raise RuntimeError("Qwen4 skeleton has no PLE layer")
    ple_emb = ple_layer.ple.ple_embedding
    ngram_emb = ple_emb.ngram_embedding
    vocab_size, emb_dim = int(ngram_emb.num_embeddings), int(ngram_emb.embedding_dim)
    size = os.path.getsize(raw_path)
    expected = vocab_size * emb_dim * 2
    if size != expected:
        raise ValueError(f"PLE raw size {size} != expected {expected} ({vocab_size}x{emb_dim} bf16)")
    ple_tensor = torch.from_file(raw_path, shared=True, size=vocab_size * emb_dim, dtype=torch.bfloat16).view(vocab_size, emb_dim)
    ple_ram = os.environ.get("MOEMEM_PLE_RAM", "0").lower() in {"1", "true", "yes", "on"}
    if ple_ram:
        from .ple_cache import load_ple_to_ram
        ple_tensor = load_ple_to_ram(raw_path, vocab_size, emb_dim, log_fn=_log if verbose else None)
    if "weight" in ngram_emb._parameters:
        del ngram_emb._parameters["weight"]
    object.__setattr__(ngram_emb, "weight", ple_tensor)
    ple_dtype = torch.float16

    if not ple_ram:
        try:
            from .ple_cache import attach_ple_compact, default_ple_cache_enabled, default_ple_cache_paths
            cache_ids, cache_table = default_ple_cache_paths(raw_path)
            if default_ple_cache_enabled() and os.path.isfile(cache_ids) and os.path.isfile(cache_table):
                ngram_emb = attach_ple_compact(ngram_emb, ple_tensor, cache_ids, cache_table)
                ple_emb.ngram_embedding = ngram_emb
                if verbose:
                    _log(f"PLE compact cache attached: {cache_ids} + {cache_table} ({os.path.getsize(cache_table) / 1e6:.1f} MB)")
        except Exception as exc:
            if verbose:
                _log(f"PLE compact cache unavailable ({exc}); using raw mmap only")

    def _cast_ple_output(module, inputs, output):
        if isinstance(output, torch.Tensor):
            if output.dtype != ple_dtype:
                return output.to(dtype=ple_dtype)
        return output

    ngram_emb.register_forward_hook(_cast_ple_output)
    if verbose:
        kind = "RAM" if ple_ram else ("compact" if ngram_emb is not ple_emb.ngram_embedding or type(ngram_emb).__name__ == "CompactNgramEmbedding" else "mmap")
        _log(f"PLE {kind} attached: {raw_path} ({size / 1e9:.2f} GB, {vocab_size}x{emb_dim})")

    # 4) Move any remaining real buffers to their target devices.
    for name, buf in list(model.named_buffers()):
        dev = _device_for_layer(name, layer_devices, embed_dev, last_dev)
        if buf.device != torch.device(f"cuda:{dev}"):
            buf.data = buf.data.to(f"cuda:{dev}")

    # Sanity: no meta parameters/buffers left, and all expected params loaded.
    meta_names = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_names:
        raise RuntimeError(f"unloaded meta parameters remain: {meta_names[:8]}")
    for name, p in model.named_parameters():
        dev = _device_for_layer(name, layer_devices, embed_dev, last_dev)
        want = torch.device(f"cuda:{dev}")
        if p.device != want:
            raise RuntimeError(f"parameter {name} on {p.device}, expected {want}")
    if verbose:
        _log(f"all parameters placed ({time.time() - t_start:.1f}s); dispatching hooks")

    dm: dict[str, torch.device] = {
        "model.embed_tokens": torch.device(f"cuda:{embed_dev}"),
        "model.rotary_emb": torch.device(f"cuda:{embed_dev}"),
        "model.hyper_connection_mixer": torch.device(f"cuda:{last_dev}"),
        "lm_head": torch.device(f"cuda:{last_dev}"),
    }
    for i in range(num_layers):
        dm[f"model.layers.{i}"] = torch.device(f"cuda:{layer_devices[i]}")
    model = dispatch_model(model, device_map=dm, main_device=torch.device(f"cuda:{embed_dev}"), force_hooks=True)
    try:
        model.config.use_cache = False
    except Exception:
        pass
    if verbose:
        _log(f"Qwen4 4-bit load complete in {time.time() - t_start:.1f}s")
    return model, tokenizer
