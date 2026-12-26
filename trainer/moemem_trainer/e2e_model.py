"""V3 end-to-end memory-expert model, hooks and top-K logit distillation helpers."""
from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import math
import os
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .model import MemoryExpert, MemoryExpertConfig, utc_now_iso
from .weights import parse_layers, format_layers_range


class E2EMemoryExpert(MemoryExpert):
    """FP32-master memory expert with v3 initialisation.

    ``gate_b = 0.0`` -> gate starts at 0.5 with no gradient vanish; ``up``
    uses Kaiming initialisation; ``down`` is zero so initial delta is exactly
    zero and the frozen base model is bit-identical at step 0.
    """

    def __init__(self, config: MemoryExpertConfig, *, gate_b_init: float = 0.0, up_init: str = "kaiming"):
        super().__init__(config, dtype=torch.float32, gate_b_init=gate_b_init, up_init=up_init)
        self.capture_delta = False
        self._captured_deltas: list[torch.Tensor] = []

    def reset_capture(self, enabled: bool) -> None:
        self.capture_delta = bool(enabled)
        self._captured_deltas = []

    def delta(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        pos = self.layer_position(layer)
        xd = x
        # Cast dtype on the parameter's own device BEFORE cross-GPU copy so PyTorch
        # uses safe cudaMemcpyAsync staging instead of a direct P2P cast kernel.
        up = self.up[pos].to(dtype=x.dtype).to(device=x.device)
        down = self.down[pos].to(dtype=x.dtype).to(device=x.device)
        gate_w = self.gate_w[pos].to(dtype=x.dtype).to(device=x.device)
        gate_b = self.gate_b[pos].to(dtype=x.dtype).to(device=x.device)
        h = F.silu(F.linear(xd, up))
        raw = F.linear(h, down)
        logits = F.linear(xd, gate_w.unsqueeze(0)).squeeze(-1) / math.sqrt(self.config.hidden) + gate_b
        gate = torch.sigmoid(logits)
        delta = gate.unsqueeze(-1) * raw
        if self.capture_delta:
            # Keep all per-layer penalty scalars on the expert device so they
            # can be stacked even when base layers span multiple GPUs.
            self._captured_deltas.append(delta.float().pow(2).mean().to(self.up.device))
        return delta

    def delta_penalty(self) -> torch.Tensor | None:
        if not self._captured_deltas:
            return None
        return torch.stack(self._captured_deltas).mean()

    def apply(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        return x + self.delta(x, layer)

    @torch.no_grad()
    def state_tensors(self):
        return super().state_tensors()

    def save_trained(
        self,
        path: str | Any,
        *,
        version: str = "v1",
        base_model: str = "",
        epoch: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        created: str | None = None,
    ) -> int:
        return self.save_safetensors(
            path, version=version, created=created or utc_now_iso(), epoch=epoch,
            metrics=metrics, base_model=base_model,
            extra={"trainer": "e2e-v3", "activation": "silu"},
        )


def find_decoder_layers(model: Any) -> list[nn.Module]:
    """Locate the decoder layer list for Qwen4/HF causal LMs or test doubles."""
    def _find(obj: Any, depth: int = 0) -> list[nn.Module] | None:
        if obj is None or depth > 4:
            return None
        layers = getattr(obj, "layers", None)
        if isinstance(layers, (list, tuple, nn.ModuleList)) and len(layers) > 0 and isinstance(layers[0], nn.Module):
            return list(layers)
        for attr in ("language_model", "model", "text_model", "transformer"):
            child = getattr(obj, attr, None)
            if child is not None and child is not obj:
                found = _find(child, depth + 1)
                if found:
                    return found
        return None
    found = _find(model)
    if not found:
        raise ValueError("cannot locate decoder layers on model")
    return found


def mixer_for_layer(layer: nn.Module) -> nn.Module:
    """Return the attention/linear-attention module whose input is the HC mixed tensor."""
    for attr in ("linear_attn", "self_attn", "attn", "mixer"):
        child = getattr(layer, attr, None)
        if isinstance(child, nn.Module):
            return child
    raise ValueError(f"cannot locate mixer module on layer {type(layer).__name__}")


class _EarlyStopCapture(Exception):
    def __init__(self, hidden: torch.Tensor):
        super().__init__("early stop capture")
        self.hidden = hidden


def _find_inner_backbone(model: Any) -> Any:
    for attr in ("language_model", "model", "text_model", "transformer"):
        child = getattr(model, attr, None)
        if child is not None and child is not model and hasattr(child, "layers"):
            return child
    return model


def _find_lm_head(model: Any) -> nn.Module:
    for attr in ("lm_head", "head"):
        child = getattr(model, attr, None)
        if isinstance(child, nn.Module):
            return child
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        emb = getter()
        if isinstance(emb, nn.Module):
            return emb
    raise ValueError("cannot locate lm_head on model")


def _module_device(mod: nn.Module, fallback: torch.device) -> torch.device:
    for p in mod.parameters():
        if p.device.type != "meta":
            return p.device
    for b in mod.buffers():
        if b.device.type != "meta":
            return b.device
    return fallback


def _move_optional(obj: Any, device: torch.device) -> Any:
    if obj is None:
        return None
    if torch.is_tensor(obj):
        return obj if obj.device == device else obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_optional(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_optional(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_optional(v, device) for k, v in obj.items()}
    return obj


def set_model_gradient_checkpointing(model: Any, enabled: bool, *, from_layer: int = 0) -> None:
    """Enable or disable gradient checkpointing globally or from a given decoder layer."""
    if enabled:
        fn = getattr(model, "gradient_checkpointing_enable", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
        try:
            layers = find_decoder_layers(model)
            for idx, layer in enumerate(layers):
                if hasattr(layer, "gradient_checkpointing"):
                    layer.gradient_checkpointing = idx >= int(from_layer)
        except Exception:
            pass
    else:
        fn = getattr(model, "gradient_checkpointing_disable", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
        try:
            for layer in find_decoder_layers(model):
                if hasattr(layer, "gradient_checkpointing"):
                    layer.gradient_checkpointing = False
        except Exception:
            pass


class MemoryHookManager:
    """Injects expert deltas into each memory-layer mixer input (Strata parity)."""

    def __init__(self, model: Any, expert: E2EMemoryExpert):
        self.model = model
        self.expert = expert
        self.handles: list[Any] = []
        self.modules: list[tuple[int, nn.Module]] = []
        self._attached = False

    def attach(self) -> None:
        if self._attached:
            return
        layers = find_decoder_layers(self.model)
        for layer_idx in self.expert.layers:
            if layer_idx < 0 or layer_idx >= len(layers):
                raise ValueError(f"memory layer {layer_idx} out of range (model has {len(layers)} layers)")
            module = mixer_for_layer(layers[layer_idx])

            def hook(mod, args, kwargs, layer_idx=layer_idx):
                x = None
                if args and torch.is_tensor(args[0]):
                    x = args[0]
                elif isinstance(kwargs.get("hidden_states"), torch.Tensor):
                    x = kwargs["hidden_states"]
                if x is None:
                    return None
                if x.shape[-1] != self.expert.hidden:
                    raise ValueError(f"layer {layer_idx} input hidden {x.shape[-1]} != expert hidden {self.expert.hidden}")
                # Never mutate parameter placement inside a forward pass:
                # expert parameters stay on one device; delta() only moves
                # activation data, so cross-device autograd stays intact.
                delta = self.expert.delta(x, layer_idx)
                new_x = x + delta
                if args and torch.is_tensor(args[0]):
                    return (new_x,) + args[1:], kwargs
                new_kwargs = dict(kwargs)
                new_kwargs["hidden_states"] = new_x
                return args, new_kwargs

            handle = module.register_forward_pre_hook(hook, with_kwargs=True)
            self.handles.append(handle)
            self.modules.append((layer_idx, module))
        self._attached = True

    def detach(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.modules.clear()
        self._attached = False

    @property
    def attached(self) -> bool:
        return self._attached

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.detach()
        return False


def freeze_base(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()


def wrap_early_layers_no_grad(model: Any, first_memory_layer: int) -> list[Any]:
    """Wrap decoder layers ``< first_memory_layer`` so forward/backward skip them."""
    layers = find_decoder_layers(model)
    wrappers: list[Any] = []
    for idx, layer in enumerate(layers):
        if idx >= first_memory_layer:
            break
        if getattr(layer, "_moemem_v3_wrapped", False):
            continue
        orig = layer.forward

        def wrapped(*args, _orig=orig, **kwargs):
            with torch.no_grad():
                return _orig(*args, **kwargs)

        layer.forward = wrapped
        layer._moemem_v3_wrapped = True
        layer._moemem_v3_orig_forward = orig
        wrappers.append(layer)
    return wrappers


def unwrap_early_layers(layers: Sequence[Any]) -> None:
    for layer in layers:
        orig = getattr(layer, "_moemem_v3_orig_forward", None)
        if orig is not None:
            layer.forward = orig
            delattr(layer, "_moemem_v3_orig_forward")
            layer._moemem_v3_wrapped = False


def infer_expert_device(model: Any, layers: Sequence[int]) -> torch.device:
    decoder_layers = find_decoder_layers(model)
    idx = min(int(l) for l in layers)
    mixer = mixer_for_layer(decoder_layers[idx])
    for param in mixer.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")


def generation_input_device(model: Any, fallback: torch.device) -> torch.device:
    """Return the device that owns the input embedding table.

    Keeps generated ``input_ids``/``attention_mask`` on the embedding device even
    when the memory expert lives on the other GPU in a balanced device map.
    """
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
            weight = getattr(emb, "weight", None)
            if weight is not None and hasattr(weight, "device"):
                return weight.device
        except Exception:
            pass
    return fallback


class E2EStudentModel:
    """Binds a frozen base model and an E2E memory expert on the exact mixer inputs."""

    def __init__(
        self,
        model: nn.Module,
        expert: E2EMemoryExpert,
        *,
        device: str | torch.device | None = None,
        compute_dtype: torch.dtype = torch.float16,
        autocast_enabled: bool = False,
        early_no_grad: bool = True,
    ):
        self.model = model
        self.expert = expert
        self.device = torch.device(device) if device is not None else next(expert.parameters()).device
        self.compute_dtype = compute_dtype
        self.use_autocast = bool(autocast_enabled)
        self.hooks = MemoryHookManager(model, expert)
        self._wrapped_early: list[Any] = []
        if early_no_grad:
            self._wrapped_early = wrap_early_layers_no_grad(model, min(expert.layers))

    def _autocast_ctx(self):
        if self.use_autocast and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=self.compute_dtype)
        return contextlib.nullcontext()

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        use_memory: bool = True,
        capture_delta: bool = False,
        keep_hooks: bool = False,
    ):
        """Run the base model with optional memory injection.

        With gradient checkpointing enabled, ``backward()`` replays the layer
        forwards and needs the memory hooks attached during that replay, so
        training passes ``keep_hooks=True`` and detaches after ``backward()``.
        """
        self.expert.reset_capture(bool(use_memory and capture_delta))
        if use_memory:
            self.hooks.attach()
        else:
            self.hooks.detach()
        try:
            with self._autocast_ctx():
                out = self.model(input_ids=input_ids, use_cache=False)
        finally:
            if use_memory and not keep_hooks:
                self.hooks.detach()
        if hasattr(out, "logits"):
            logits = out.logits
        elif isinstance(out, Mapping) and "logits" in out:
            logits = out["logits"]
        elif isinstance(out, (tuple, list)):
            logits = out[0]
        else:
            logits = out
        if capture_delta:
            penalty = self.expert.delta_penalty()
            if penalty is not None and penalty.device != logits.device:
                penalty = penalty.to(logits.device)
            return logits, penalty
        return logits

    def teacher_topk(self, input_ids: torch.Tensor, *, k: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            logits = self.forward_logits(input_ids, use_memory=False)
        return torch.topk(logits.float(), k=min(int(k), logits.shape[-1]), dim=-1)

    def can_cache_early_hidden(self, start_layer: int | None = None) -> bool:
        """Return True iff layers >= start_layer can run cleanly from cached layer-(start_layer-1) hidden states."""
        s = min(self.expert.layers) if start_layer is None else int(start_layer)
        if s <= 0:
            return False
        try:
            layers = find_decoder_layers(self.model)
            _find_lm_head(self.model)
        except Exception:
            return False
        if s >= len(layers):
            return False
        for layer in layers[s:]:
            if getattr(layer, "ple", None) is not None:
                return False
        return True

    def forward_until_layer(
        self,
        input_ids: torch.Tensor,
        stop_layer: int,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run frozen layers 0..stop_layer-1 once and return the hidden_states entering stop_layer."""
        layers = find_decoder_layers(self.model)
        stop = int(stop_layer)
        if stop <= 0 or stop >= len(layers):
            raise ValueError(f"stop_layer {stop} out of range (num_layers={len(layers)})")
        self.hooks.detach()
        in_dev = generation_input_device(self.model, self.device)
        ids = input_ids.to(device=in_dev)
        kwargs: dict[str, Any] = {"input_ids": ids, "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask.to(device=in_dev)

        def _capture_hook(mod, args, kw):
            x = None
            if args and torch.is_tensor(args[0]):
                x = args[0]
            elif isinstance(kw.get("hidden_states"), torch.Tensor):
                x = kw["hidden_states"]
            if x is None:
                raise RuntimeError(f"could not capture hidden_states at layer {stop}")
            raise _EarlyStopCapture(x.detach().clone())

        handle = layers[stop].register_forward_pre_hook(_capture_hook, with_kwargs=True)
        try:
            with torch.no_grad(), self._autocast_ctx():
                self.model(**kwargs)
        except _EarlyStopCapture as cap:
            return cap.hidden
        finally:
            handle.remove()
        raise RuntimeError(f"layer {stop} was never reached during forward_until_layer")

    def forward_from_layer(
        self,
        hidden_states: torch.Tensor,
        start_layer: int,
        *,
        attention_mask: torch.Tensor | None = None,
        use_memory: bool = True,
        capture_delta: bool = False,
        keep_hooks: bool = False,
    ):
        """Resume forward pass from cached layer-(start_layer-1) hidden states through lm_head."""
        layers = find_decoder_layers(self.model)
        start = int(start_layer)
        if start < 0 or start >= len(layers):
            raise ValueError(f"start_layer {start} out of range (num_layers={len(layers)})")
        inner = _find_inner_backbone(self.model)
        lm_head = _find_lm_head(self.model)
        first_dev = _module_device(layers[start], self.device)
        h = hidden_states.to(device=first_dev)
        if self.compute_dtype is not None and not h.is_floating_point() and first_dev.type == "cuda":
            h = h.to(dtype=self.compute_dtype)
        if use_memory and torch.is_grad_enabled() and not h.requires_grad:
            # Ensure gradient-checkpointing layers retain the backward graph even when
            # trainable memory deltas are injected inside the first late layer.
            if any(bool(getattr(ly, "gradient_checkpointing", False)) for ly in layers[start:]):
                h = h.detach().requires_grad_(True)

        self.expert.reset_capture(bool(use_memory and capture_delta))
        if use_memory:
            self.hooks.attach()
        else:
            self.hooks.detach()
        try:
            with self._autocast_ctx():
                if hasattr(inner, "hyper_connection_mixer") and hasattr(inner, "rotary_emb"):
                    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
                        create_compression_mask,
                        create_recurrent_attention_mask,
                    )
                    batch_size, seq_len = int(h.shape[0]), int(h.shape[1])
                    rot_dev = _module_device(inner.rotary_emb, first_dev)
                    pos_ids = torch.arange(seq_len, device=rot_dev).view(1, 1, -1).expand(3, batch_size, -1)
                    pos_stub = torch.empty((batch_size, seq_len, 1), device=rot_dev, dtype=h.dtype)
                    position_embeddings = inner.rotary_emb(pos_stub, pos_ids)
                    attn_2d = attention_mask.to(device=first_dev) if attention_mask is not None else None
                    h_stub = h[:, :, : int(inner.config.hidden_size)]
                    mask_kwargs = {
                        "config": inner.config,
                        "inputs_embeds": h_stub,
                        "attention_mask": attn_2d,
                        "cache": None,
                    }
                    indexed_mask = create_compression_mask(**mask_kwargs)
                    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
                    for layer in layers[start:]:
                        ldev = _module_device(layer, h.device)
                        if h.device != ldev:
                            h = h.to(ldev)
                        pe_dev = _move_optional(position_embeddings, ldev)
                        am_dev = _move_optional(indexed_mask, ldev)
                        cm_dev = _move_optional(conv_mask, ldev)
                        h = layer(
                            h,
                            position_embeddings=pe_dev,
                            attention_mask=am_dev,
                            conv_mask=cm_dev,
                            cache=None,
                            ple_input_ids=None,
                        )
                    mdev = _module_device(inner.hyper_connection_mixer, h.device)
                    h = inner.hyper_connection_mixer(h.to(mdev))
                else:
                    for layer in layers[start:]:
                        ldev = _module_device(layer, h.device)
                        if h.device != ldev:
                            h = h.to(ldev)
                        h = layer(h)
                    norm = getattr(inner, "norm", None)
                    if isinstance(norm, nn.Module):
                        ndev = _module_device(norm, h.device)
                        h = norm(h.to(ndev))
                hdev = _module_device(lm_head, h.device)
                logits = lm_head(h.to(hdev))
        finally:
            if use_memory and not keep_hooks:
                self.hooks.detach()
        if capture_delta:
            penalty = self.expert.delta_penalty()
            if penalty is not None and penalty.device != logits.device:
                penalty = penalty.to(logits.device)
            return logits, penalty
        return logits

    def release_early_layers(self, stop_layer: int | None = None) -> int:
        """Drop weights of frozen layers < stop_layer and embed_tokens to free GPU0 VRAM."""
        stop = min(self.expert.layers) if stop_layer is None else int(stop_layer)
        inner = _find_inner_backbone(self.model)
        layers = getattr(inner, "layers", None)
        if not isinstance(layers, nn.ModuleList) or stop <= 0:
            return 0
        released = 0
        for idx in range(min(stop, len(layers))):
            if not isinstance(layers[idx], nn.Identity):
                layers[idx] = nn.Identity()
                released += 1
        if hasattr(inner, "embed_tokens") and not isinstance(inner.embed_tokens, nn.Identity):
            inner.embed_tokens = nn.Identity()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return released

    def generate(self, input_ids: torch.Tensor, *, max_new_tokens: int = 64, eos_token_id: int | None = None, pad_token_id: int | None = None) -> torch.Tensor:
        self.hooks.attach()
        try:
            input_ids = input_ids.to(device=generation_input_device(self.model, self.device))
            attention_mask = torch.ones_like(input_ids)
            kwargs: dict[str, Any] = {
                "input_ids": input_ids, "attention_mask": attention_mask,
                "max_new_tokens": int(max_new_tokens), "do_sample": False,
                "use_cache": True,
            }
            if pad_token_id is not None:
                kwargs["pad_token_id"] = int(pad_token_id)
            if eos_token_id is not None:
                kwargs["eos_token_id"] = int(eos_token_id)
            with torch.no_grad(), self._autocast_ctx():
                return self.model.generate(**kwargs)
        finally:
            self.hooks.detach()


def topk_values_indices(logits: torch.Tensor, k: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    kk = min(int(k), logits.shape[-1])
    return torch.topk(logits.float(), k=kk, dim=-1)


def kl_topk_loss(
    student_logits: torch.Tensor,
    teacher_indices: torch.Tensor,
    teacher_values: torch.Tensor,
    *,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Temperature-scaled KL from teacher top-K distribution to student restricted to those ids."""
    if student_logits.numel() == 0:
        return student_logits.sum() * 0.0
    indices = teacher_indices.to(device=student_logits.device, dtype=torch.long)
    values = teacher_values.to(device=student_logits.device, dtype=torch.float32)
    safe_idx = indices.clamp(min=0)
    student_k = torch.gather(student_logits.float(), -1, safe_idx)
    t = max(float(temperature), 1e-6)
    if mask is None:
        valid = torch.isfinite(values) & (indices >= 0)
    else:
        valid = mask.to(device=student_logits.device, dtype=torch.bool) & (indices >= 0)
    log_p = F.log_softmax(torch.where(valid, values / t, torch.full_like(values, -1e9)), dim=-1)
    log_q = F.log_softmax(torch.where(valid, student_k / t, torch.full_like(student_k, -1e9)), dim=-1)
    p = log_p.exp()
    kl = torch.where(valid, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1)
    if mask is not None:
        denom = valid.any(dim=-1).float().sum().clamp(min=1.0)
        kl = kl[valid.any(dim=-1)].sum() / denom
    else:
        kl = kl.mean()
    return kl * (t * t)


LOG = logging.getLogger(__name__)


def ensure_safe_cuda_p2p() -> bool:
    """Disable CUDA peer-to-peer DMA when cross-GPU copies corrupt data.

    Some dual-GPU hosts without ``iommu=pt`` report ``can_access_peer=True``
    while peer DMA silently zeroes cross-GPU copies.  Probe a tiny tensor
    copy once; only call ``cudaDeviceDisablePeerAccess`` if corruption is
    actually observed.  Returns True iff P2P was disabled.
    """
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    n = torch.cuda.device_count()
    # Touch EVERY (src, dst) direction before checking/disabling so PyTorch's
    # lazy peer-access initialization has run on every ordered pair; breaking
    # early leaves the reverse pair uninitialized and lets later ops (such as
    # bitsandbytes quantize_4bit or accelerate hooks) re-enable broken P2P.
    corrupted = False
    probe_f32 = torch.arange(1, 17, dtype=torch.float32)
    probe_i64 = torch.arange(1, 17, dtype=torch.int64)
    for src in range(n):
        for dst in range(n):
            if src == dst:
                continue
            t_dst = probe_f32.to(f"cuda:{src}").to(f"cuda:{dst}")
            torch.cuda.synchronize(src)
            torch.cuda.synchronize(dst)
            if not torch.equal(t_dst.cpu(), probe_f32):
                corrupted = True
    if not corrupted:
        return False
    lib = None
    for soname in ("libcudart.so.12", "libcudart.so.11", "libcudart.so"):
        try:
            lib = ctypes.CDLL(soname)
            break
        except OSError:
            continue
    if lib is None:
        LOG.warning("CUDA P2P copy corruption detected but libcudart could not be loaded")
        return False
    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaDeviceCanAccessPeer.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.cudaDeviceDisablePeerAccess.argtypes = [ctypes.c_int]
    lib.cudaGetLastError.restype = ctypes.c_int
    disabled_any = False
    for src in range(n):
        torch.cuda.set_device(src)
        lib.cudaSetDevice(src)
        torch.empty(1, device=f"cuda:{src}")
        for dst in range(n):
            if src == dst:
                continue
            can = ctypes.c_int(0)
            lib.cudaDeviceCanAccessPeer(ctypes.byref(can), src, dst)
            if can.value:
                rc = lib.cudaDeviceDisablePeerAccess(dst)
                lib.cudaGetLastError()
                if rc == 0:
                    disabled_any = True
    torch.cuda.set_device(0)
    lib.cudaSetDevice(0)
    # Re-verify that cross-GPU copies now match via host staging for float & int.
    for probe in (probe_f32, probe_i64):
        for src in range(n):
            for dst in range(n):
                if src == dst:
                    continue
                t_dst = probe.to(f"cuda:{src}").to(f"cuda:{dst}")
                torch.cuda.synchronize(src)
                torch.cuda.synchronize(dst)
                if not torch.equal(t_dst.cpu(), probe):
                    raise RuntimeError(f"cross-GPU copy ({probe.dtype}) cuda:{src}->cuda:{dst} still corrupted after disabling P2P")
    if disabled_any:
        LOG.warning("disabled broken CUDA P2P peer access after detecting cross-GPU copy corruption")
    return disabled_any


def load_4bit_base(
    model_path: str,
    *,
    load_in_4bit: bool = True,
    device_map: str = "balanced",
    compute_dtype: torch.dtype = torch.float16,
    quant_cache_dir: str | None = None,
    skip_early_layers: int = 0,
):
    """Load the HuggingFace Qwen4 base, optionally in bitsandbytes NF4 4-bit."""
    if is_qwen4_model_path(model_path):
        if not load_in_4bit:
            raise RuntimeError(
                "Qwen4MoE base must be loaded 4-bit via the custom per-expert "
                "NF4 loader (load_in_4bit=False is unsupported)"
            )
        from .qwen4_loader import load_qwen4_4bit_base
        return load_qwen4_4bit_base(
            model_path,
            device_map=device_map,
            compute_dtype=compute_dtype,
            cache_dir=quant_cache_dir,
            skip_early_layers=skip_early_layers,
        )
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    from .chat_template import ensure_chat_template
    ensure_chat_template(tokenizer, model_path)
    kwargs: dict[str, Any] = {
        "local_files_only": True, "trust_remote_code": True,
        "torch_dtype": compute_dtype, "device_map": device_map,
    }
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    return model, tokenizer


def is_qwen4_model_path(model_path: str) -> bool:
    """Detect an official Qwen4MoE checkpoint from its local config.json."""
    config_path = os.path.join(str(model_path), "config.json")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return False
    if cfg.get("model_type") == "qwen4_moe":
        return True
    return any("Qwen4Moe" in str(arch) for arch in (cfg.get("architectures") or []))


def infer_hidden_size(model: Any) -> int:
    cfg = getattr(model, "config", None)
    seen = 0
    while cfg is not None and seen < 4:
        hidden = getattr(cfg, "hidden_size", None)
        if isinstance(hidden, int) and hidden > 0:
            return hidden
        cfg = getattr(cfg, "text_config", None) or getattr(cfg, "language_config", None)
        seen += 1
    raise ValueError("cannot infer hidden size from model config")


def build_e2e_model(
    model_path: str,
    *,
    layers: str | Sequence[int] = "20-35",
    rank: int = 256,
    base_model: str = "",
    version: str = "v1",
    device_map: str = "balanced",
    load_in_4bit: bool = True,
    gate_b_init: float = 0.0,
    freeze: bool = True,
    quant_cache_dir: str | None = None,
    gradient_checkpointing: bool = True,
    skip_early_layers: int = 0,
):
    """Load the shared 4-bit base and attach a fresh v3 memory expert."""
    if str(device_map).lower() != "cpu":
        ensure_safe_cuda_p2p()
    model, tokenizer = load_4bit_base(
        model_path,
        load_in_4bit=load_in_4bit,
        device_map=device_map,
        quant_cache_dir=quant_cache_dir,
        skip_early_layers=skip_early_layers,
    )
    layer_tuple = parse_layers(layers)
    set_model_gradient_checkpointing(
        model,
        bool(gradient_checkpointing),
        from_layer=min(layer_tuple),
    )
    try:
        model.config.use_cache = False
    except Exception:
        pass
    hidden = infer_hidden_size(model)
    config = MemoryExpertConfig(layers=layer_tuple, rank=int(rank), hidden=hidden, base_model=base_model or model_path, version=version)
    expert = E2EMemoryExpert(config, gate_b_init=gate_b_init)
    if freeze:
        freeze_base(model)
    target_device = infer_expert_device(model, layer_tuple)
    expert.to(target_device)
    student = E2EStudentModel(
        model, expert, device=target_device, compute_dtype=torch.float16,
        autocast_enabled=target_device.type == "cuda", early_no_grad=True,
    )
    return student, tokenizer, config
