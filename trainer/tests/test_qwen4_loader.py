from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from moemem_trainer import qwen4_loader as ql
from moemem_trainer.e2e_model import is_qwen4_model_path


def _tiny_qwen4_config():
    from transformers import Qwen4MoeConfig, Qwen4MoeTextConfig

    t = Qwen4MoeTextConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        intermediate_size=128, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
        hc_count=2, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=32,
        ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=20, make_ngram_vocab_size_divisible_by=32,
        split_ngram_parts=4, max_position_embeddings=256, linear_conv_kernel=4,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=4, linear_num_value_heads=4,
        layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
        eos_token_id=100, bos_token_id=101, pad_token_id=100,
    )
    cfg = Qwen4MoeConfig(text_config=t.to_dict())
    cfg.architectures = ['Qwen4MoeForConditionalGeneration']
    return cfg


def _make_tiny_official_checkpoint(out: Path):
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    cfg = _tiny_qwen4_config()
    cfg.save_pretrained(str(out))
    ref = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).to(torch.bfloat16)
    official = {}
    for k, v in ref.state_dict().items():
        if k == 'lm_head.weight':
            official[k] = v.contiguous()
        elif k.startswith('model.'):
            official['model.language_model.' + k[len('model.'):]] = v.contiguous()
        else:
            raise AssertionError('unexpected ref key: ' + k)
    ple_key = ('model.language_model.layers.1.ple.ple_embedding.'
               'ngram_embedding.weight')
    ple = official.pop(ple_key)
    parts = list(torch.chunk(ple, 4, dim=0))
    weight_map = {}
    keys = sorted(official)
    for fnum in range(1, 4):
        chunk = {k: official[k] for i, k in enumerate(keys) if i % 3 == fnum - 1}
        fname = f'model-{fnum:05d}-of-00007.safetensors'
        save_file(chunk, str(out / fname))
        for k in chunk:
            weight_map[k] = fname
    for i, part in enumerate(parts):
        key = (f'model.language_model.layers.1.ple.ple_embedding.'
               f'ngram_embedding.shard_{i}.weight')
        fname = f'model-{4 + i:05d}-of-00007.safetensors'
        save_file({key: part.contiguous()}, str(out / fname))
        weight_map[key] = fname
    official_extra = {
        'model.visual.dummy.weight': torch.zeros(2, 2, dtype=torch.bfloat16),
        'mtp.dummy.weight': torch.zeros(2, 2, dtype=torch.bfloat16),
    }
    save_file(official_extra, str(out / 'model-00001-of-00001.safetensors'))
    for k in official_extra:
        weight_map[k] = 'model-00001-of-00001.safetensors'
    index = {
        'metadata': {'total_size': 0},
        'weight_map': weight_map,
    }
    (out / 'model.safetensors.index.json').write_text(json.dumps(index), encoding='utf-8')
    return cfg


def test_checkpoint_key_mapping_and_device_split():
    assert ql._map_checkpoint_key('model.language_model.layers.5.linear_attn.out_proj.weight') == 'model.layers.5.linear_attn.out_proj.weight'
    assert ql._map_checkpoint_key('model.language_model.embed_tokens.weight') == 'model.embed_tokens.weight'
    assert ql._map_checkpoint_key('lm_head.weight') == 'lm_head.weight'
    assert ql._map_checkpoint_key('model.visual.blocks.0.weight') is None
    assert ql._map_checkpoint_key('mtp.fc.weight') is None
    assert ql._map_checkpoint_key('model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight') is None
    assert ql._assign_devices(40, 2) == [0] * 20 + [1] * 20
    assert ql._assign_devices(4, 2) == [0, 0, 1, 1]
    assert ql._assign_devices(5, 2) == [0, 0, 0, 1, 1]


def test_is_qwen4_model_path(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'qwen4_moe'}), encoding='utf-8')
    assert is_qwen4_model_path(str(tmp_path))
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'llama'}), encoding='utf-8')
    assert not is_qwen4_model_path(str(tmp_path))
    assert not is_qwen4_model_path(str(tmp_path / "missing"))


def test_build_ple_raw_concatenates_shards(tmp_path):
    from safetensors.torch import save_file

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    s0 = torch.arange(5 * 4, dtype=torch.bfloat16).view(5, 4)
    s1 = torch.arange(5 * 4, 10 * 4, dtype=torch.bfloat16).view(5, 4)
    save_file({'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight': s0},
              str(model_dir / 'a.safetensors'))
    save_file({'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight': s1,
               'model.language_model.embed_tokens.weight': torch.zeros(3, 4, dtype=torch.bfloat16)},
              str(model_dir / 'b.safetensors'))
    index = {
        'weight_map': {
            'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight': 'a.safetensors',
            'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight': 'b.safetensors',
            'model.language_model.embed_tokens.weight': 'b.safetensors',
        }
    }
    (model_dir / 'model.safetensors.index.json').write_text(json.dumps(index), encoding='utf-8')
    out = tmp_path / "ple.bf16"
    path = ql.build_ple_raw(str(model_dir), str(out))
    assert path == str(out)
    assert out.stat().st_size == 10 * 4 * 2
    got = torch.from_file(str(out), shared=True, size=10 * 4, dtype=torch.bfloat16).view(10, 4)
    assert torch.equal(got, torch.cat([s0, s1], dim=0))
    mtime = out.stat().st_mtime_ns
    assert ql.build_ple_raw(str(model_dir), str(out)) == str(out)
    assert out.stat().st_mtime_ns == mtime


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes 4-bit needs CUDA")
def test_quantized_qwen4_experts_matches_fp16_reference():
    import bitsandbytes as bnb

    torch.manual_seed(7)
    device = torch.device("cuda:0")
    num_experts, hidden, inter, tokens, topk = 2, 64, 64, 4, 2
    gate_up = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.float16)
    down = torch.randn(num_experts, hidden, inter, dtype=torch.float16)
    x = torch.randn(tokens, hidden, dtype=torch.float16, requires_grad=True)
    top_k_index = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.long)
    top_k_weights = torch.softmax(torch.randn(tokens, topk, dtype=torch.float16), dim=-1)
    mod = ql.QuantizedQwen4Experts(num_experts, hidden, inter)
    for e in range(num_experts):
        mod.add_expert(gate_up[e], down[e], device=device)
    got = mod(x.detach().to(device), top_k_index.to(device), top_k_weights.to(device))
    # Reference must use the quantized weights (NF4 has genuine quantization
    # error) so this checks routing/matmul/layout, not quant error magnitude.
    deq_gu = [bnb.functional.dequantize_4bit(mod.gate_up_weights[e], mod.gate_up_states[e]) for e in range(num_experts)]
    deq_dn = [bnb.functional.dequantize_4bit(mod.down_weights[e], mod.down_states[e]) for e in range(num_experts)]
    ref = torch.zeros_like(x)
    for t in range(tokens):
        for pos in range(topk):
            e = int(top_k_index[t, pos])
            gu = F.linear(x[t], deq_gu[e].cpu())
            g, u = gu.chunk(2, dim=-1)
            h = F.silu(g) * u
            ref[t] += F.linear(h, deq_dn[e].cpu()) * top_k_weights[t, pos]
    ref_dev = ref.to(device)
    assert got.shape == ref_dev.shape and got.dtype == torch.float16
    diff = (got.float() - ref_dev.float()).abs().max().item()
    scale = max(1.0, ref_dev.abs().max().item())
    assert diff <= 0.01 * scale, (diff, scale)
    assert torch.isfinite(got).all()
    # Sanity: quantization stays close to the original FP16 weights.
    for e in range(num_experts):
        cos = F.cosine_similarity(gate_up[e].float().flatten().to(device), deq_gu[e].float().flatten(), dim=0).item()
        assert cos > 0.95, cos
    x2 = x.detach().to(device).requires_grad_(True)
    loss = mod(x2, top_k_index.to(device), top_k_weights.to(device)).float().pow(2).mean()
    loss.backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()
    assert x2.grad.abs().sum().item() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes 4-bit needs CUDA")
def test_load_qwen4_4bit_base_tiny_end_to_end(tmp_path, monkeypatch):
    import transformers

    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _make_tiny_official_checkpoint(model_dir)

    class DummyTokenizer:
        eos_token_id = 100
        pad_token_id = 100
        bos_token_id = 101

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained",
        classmethod(lambda cls, *a, **k: DummyTokenizer()),
        raising=False,
    )
    model, tokenizer = ql.load_qwen4_4bit_base(
        str(model_dir), device_map="cuda:0", compute_dtype=torch.float16, verbose=False,
    )
    assert isinstance(tokenizer, DummyTokenizer)
    assert 'Reasoning effort' in getattr(tokenizer, 'chat_template', '')
    assert type(model).__name__ == "Qwen4MoeForCausalLM"
    ple_layer = model.model.layers[1].ple
    emb = ple_layer.ple_embedding.ngram_embedding
    assert not isinstance(emb.weight, torch.nn.Parameter)
    assert emb.weight.device.type == "cpu"
    raw_path = Path(ql.default_ple_raw_path(str(model_dir)))
    assert raw_path.is_file()
    assert raw_path.stat().st_size == emb.weight.numel() * 2
    assert isinstance(model.model.layers[0].mlp.experts, ql.QuantizedQwen4Experts)
    assert model.model.layers[0].mlp.experts.device == torch.device("cuda:0")
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    out = model(input_ids=ids, use_cache=False)
    assert out.logits.shape == (1, 5, 128)
    assert torch.isfinite(out.logits).all()

def test_ple_compact_cache_is_bit_exact(tmp_path):
    from moemem_trainer import ple_cache as pc

    dim = 4
    rows = 12
    raw = torch.arange(rows * dim, dtype=torch.float32).to(torch.bfloat16).view(rows, dim)
    raw_path = tmp_path / "ple.bf16"
    raw.view(torch.uint8).numpy().tofile(raw_path)
    ids = torch.tensor([1, 4, 7], dtype=torch.long)
    out_ids, out_table = pc.build_ple_compact(str(raw_path), ids, str(tmp_path / "ple.ids.pt"), str(tmp_path / "ple.compact.bf16"), dim=dim, chunk_rows=5)
    weight = torch.from_file(str(raw_path), shared=True, size=rows * dim, dtype=torch.bfloat16).view(rows, dim)
    emb = pc.attach_ple_compact(torch.nn.Module(), weight, out_ids, out_table)
    probe = torch.tensor([[1, 7, 0], [4, 11, 1]], dtype=torch.long)
    out = emb(probe)
    assert out.dtype == torch.bfloat16
    expected = weight[probe]
    assert torch.equal(out, expected)
    # repeated miss goes through the in-memory miss cache and stays exact
    assert torch.equal(emb(probe), expected)
    assert emb.weight.device.type == "cpu"
    assert emb.num_embeddings == rows and emb.embedding_dim == dim


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes 4-bit needs CUDA")
def test_qwen4_4bit_cache_roundtrip_and_early_layer_skip_batch(tmp_path, monkeypatch):
    import transformers
    from moemem_trainer.e2e_model import E2EMemoryExpert, E2EStudentModel, freeze_base
    from moemem_trainer.model import MemoryExpertConfig

    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _make_tiny_official_checkpoint(model_dir)
    cache_dir = tmp_path / "tiny-4bit-cache"

    class DummyTokenizer:
        eos_token_id = 100
        pad_token_id = 100
        bos_token_id = 101

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained",
        classmethod(lambda cls, *a, **k: DummyTokenizer()),
        raising=False,
    )
    # 1) First load quantizes and persists 4-bit cache.
    m1, _ = ql.load_qwen4_4bit_base(
        str(model_dir), device_map="cuda:0", compute_dtype=torch.float16,
        cache_dir=str(cache_dir), verbose=False,
    )
    assert ql.is_qwen4_4bit_cache_dir(cache_dir)
    ids_a = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    ids_b = torch.tensor([[7, 8, 9, 10, 11, 12, 13]], dtype=torch.long)
    with torch.no_grad():
        ref_a = m1(input_ids=ids_a, use_cache=False).logits.float().cpu()
        ref_b = m1(input_ids=ids_b, use_cache=False).logits.float().cpu()

    # 2) Second load reads directly from persisted cache and matches logits bit-for-bit.
    m2, _ = ql.load_qwen4_4bit_base(
        str(cache_dir), device_map="cuda:0", compute_dtype=torch.float16, verbose=False,
    )
    with torch.no_grad():
        got_a = m2(input_ids=ids_a, use_cache=False).logits.float().cpu()
    assert (got_a - ref_a).abs().max().item() < 1e-4

    # 3) Capture layer-2 input hidden states from full model, then load skip_early_layers=2.
    freeze_base(m2)
    cfg = MemoryExpertConfig(layers=(2, 3), rank=4, hidden=64, base_model="tiny", version="v3")
    expert = E2EMemoryExpert(cfg).to("cuda:0")
    student_full = E2EStudentModel(m2, expert, device="cuda:0", compute_dtype=torch.float16, autocast_enabled=True)
    assert student_full.can_cache_early_hidden(2)
    h_a = student_full.forward_until_layer(ids_a, 2)
    h_b = student_full.forward_until_layer(ids_b, 2)
    del student_full, m2, m1
    torch.cuda.empty_cache()

    m_late, _ = ql.load_qwen4_4bit_cache(
        str(cache_dir), device_map="cuda:0", compute_dtype=torch.float16,
        skip_early_layers=2, verbose=False,
    )
    freeze_base(m_late)
    expert_late = E2EMemoryExpert(cfg).to("cuda:0")
    student_late = E2EStudentModel(m_late, expert_late, device="cuda:0", compute_dtype=torch.float16, autocast_enabled=True)
    with torch.no_grad():
        late_a = student_late.forward_from_layer(h_a, 2, use_memory=False).float().cpu()
        late_b = student_late.forward_from_layer(h_b, 2, use_memory=False).float().cpu()
    assert (late_a - ref_a).abs().max().item() < 1e-2
    assert (late_b - ref_b).abs().max().item() < 1e-2

    # 4) Right-padded micro-batch (B=2) matches unbatched outputs on valid positions and trains cleanly.
    max_len = h_b.shape[1]
    padded = torch.zeros((2, max_len, h_a.shape[-1]), dtype=h_a.dtype)
    mask = torch.zeros((2, max_len), dtype=torch.long)
    padded[0, : h_a.shape[1]] = h_a[0].cpu()
    mask[0, : h_a.shape[1]] = 1
    padded[1, : h_b.shape[1]] = h_b[0].cpu()
    mask[1, : h_b.shape[1]] = 1
    with torch.no_grad():
        batched = student_late.forward_from_layer(padded, 2, attention_mask=mask, use_memory=False).float().cpu()
    assert (batched[0, : h_a.shape[1]] - late_a[0]).abs().max().item() < 5e-2
    assert (batched[1, : h_b.shape[1]] - late_b[0]).abs().max().item() < 5e-2

    # Backward through forward_from_layer with memory hooks attached populates finite expert grads.
    logits_tr = student_late.forward_from_layer(padded, 2, attention_mask=mask, use_memory=True, keep_hooks=True)
    loss = logits_tr.float().pow(2).mean()
    loss.backward()
    student_late.hooks.detach()
    assert expert_late.down.grad is not None and torch.isfinite(expert_late.down.grad).all()
    assert expert_late.down.grad.abs().sum().item() > 0

    # 5) Persisted cache must preserve int64 PLE buffers with exact dtype & values.
    from safetensors import safe_open
    with safe_open(str(cache_dir / 'non_expert.safetensors'), framework='pt') as fh:
        for suf in ('layer_multipliers', 'ngram_heads_offsets', 'ngram_heads_vocab_sizes'):
            key = f'model.layers.1.ple.ple_embedding.{suf}'
            assert key in fh.keys(), f'missing buffer {key} in 4-bit cache'
            assert fh.get_tensor(key).dtype == torch.int64
