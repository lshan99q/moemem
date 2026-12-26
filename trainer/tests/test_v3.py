from __future__ import annotations

import json
import types
from pathlib import Path
import pytest
import torch
from torch import nn

from moemem_trainer import augment, parity
from moemem_trainer.e2e_model import (
    E2EMemoryExpert, E2EStudentModel, MemoryHookManager, freeze_base,
    kl_topk_loss, wrap_early_layers_no_grad, unwrap_early_layers,
)
from moemem_trainer.e2e_train import (
    E2ETrainSettings, E2ETrainer, prepare_training_samples, tokenize_sample,
    evaluate_heldout, judge_answer, normalize_text, build_chat_prompt_ids,
    post_train_eval_http, make_memory_messages, extract_answer_topk,
    select_best_epoch_candidate,
)
from moemem_trainer.model import MemoryExpertConfig
from moemem_trainer.weights import load_memory_file, parse_layers


MEMORY = {
    'id': 'mem-1', 'summary': '老大每天早上六点半起床',
    'detail': '起床后喝一杯黑咖啡', 'category': '生活习惯', 'pinned': True,
}

class TinyTokenizer:
    eos_token_id = 1
    pad_token_id = 0
    bos_token_id = 2
    def encode(self, text, add_special_tokens=False):
        if not hasattr(self, 'encoded'):
            self.encoded = []
        self.encoded.append(str(text))
        return [2] + [3 + (ord(ch) % 60) for ch in str(text)]
    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(0x4e00 + int(i) % 200) for i in ids)
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return '\n'.join(m['role'] + ':' + m['content'] for m in messages) + '\nassistant:'


class TinyMixer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        nn.init.eye_(self.proj.weight)
    def forward(self, hidden_states, **kwargs):
        return self.proj(hidden_states)


class TinyLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.linear_attn = TinyMixer(hidden)
    def forward(self, hidden_states):
        return hidden_states + 0.25 * self.linear_attn(hidden_states)


class TinyModel(nn.Module):
    def __init__(self, vocab=64, hidden=8, layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([TinyLayer(hidden) for _ in range(layers)])
        self.head = nn.Linear(hidden, vocab, bias=False)
    def forward(self, input_ids, use_cache=False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return types.SimpleNamespace(logits=self.head(h))
    def generate(self, input_ids, max_new_tokens=4, **kwargs):
        ids = input_ids
        for _ in range(int(max_new_tokens)):
            logits = self.forward(ids).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
        return ids


def make_student(layers='0-1', rank=4, hidden=8, *, down_scale=0.0, mask_layers=None):
    torch.manual_seed(1234)
    model = TinyModel(vocab=64, hidden=hidden, layers=2)
    freeze_base(model)
    cfg = MemoryExpertConfig(layers=parse_layers(layers), rank=rank, hidden=hidden,
                             base_model='tiny', version='v1')
    expert = E2EMemoryExpert(cfg).to(torch.device('cpu'))
    if down_scale:
        with torch.no_grad():
            expert.down.normal_(0.0, down_scale)
    student = E2EStudentModel(model, expert, device='cpu', compute_dtype=torch.float32,
                              autocast_enabled=False, early_no_grad=True)
    return student, TinyTokenizer()


def test_augment_fallback_dataset_heldout_and_generic(tmp_path):
    calls = []
    def chat_fn(messages, **options):
        calls.append((messages, options))
        sys_text = messages[0]['content'] if messages else ''
        if messages and messages[0]['role'] == 'system':
            return '不是 JSON'
        return '答案:' + query_of(messages)
    def query_of(messages):
        for m in reversed(messages):
            if m['role'] == 'user':
                return m['content']
        return ''
    memories = [dict(MEMORY), {'id': 'mem-2', 'summary': '老大养了一只猫叫年糕', 'detail': '橘猫', 'category': '宠物', 'pinned': False}]
    ds = augment.build_augmented_dataset(chat_fn, memories, queries_per_memory=10,
                                         heldout_ratio=0.2, generic_count=5, seed=7)
    assert len(ds['memories']) == 2
    for mid in ('mem-1', 'mem-2'):
        tr = [r for r in ds['train_memory'] if r['memory_id'] == mid]
        he = [r for r in ds['heldout'] if r['memory_id'] == mid]
        assert len(tr) + len(he) == 10
        assert len(he) >= 3
        assert not ({r['query'] for r in tr} & {r['query'] for r in he})
    assert all(r['sample_weight'] == 1.5 for r in ds['train_memory'] if r['memory_id'] == 'mem-1')
    assert all(r['sample_weight'] == 1.0 for r in ds['train_memory'] if r['memory_id'] == 'mem-2')
    assert len(ds['attribution']) == augment.DEFAULT_ATTRIBUTION_COUNT
    assert all(r['style'] == 'attribution' and r['kind'] == 'memory' for r in ds['attribution'])
    assert all(r['memory_id'] == augment.ATTRIBUTION_MEMORY_ID and r['memory'] for r in ds['attribution'])
    assert any('工具' in r['query'] or '怎么知道' in r['query'] for r in ds['attribution'])
    assert all(any(k in r['answer'] for k in ('聊', '提过', '记住', '记性', '说过', '念叨')) for r in ds['attribution'])
    for r in ds['attribution']:
        for bad in augment.ATTRIBUTION_FORBIDDEN_TERMS:
            assert bad not in r['answer'], f'forbidden tech term {bad!r} in attribution answer {r["answer"]!r}'
    assert len(ds['train']) == len(ds['train_memory']) + len(ds['attribution']) + len(ds['pushback']) + len(ds['generic'])
    assert len(ds['generic']) == 5
    assert all(r['kind'] == 'generic' and r['memory'] is None for r in ds['generic'])
    teacher_calls = [m for m, o in calls if len(m) >= 2 and m[0]['role'] == 'system' and '[MoEMem 长期记忆]' in m[0]['content']]
    assert teacher_calls, 'teacher must receive the memory system prompt'
    assert all(o.get('moemem_context') is False for m, o in calls if m and m[0]['role'] == 'user')
    assert all(o.get('reasoning_effort') == 'off' for _, o in calls)
    styles = {r['style'] for m in (ds['train_memory'] + ds['heldout']) for r in [m]}
    assert styles <= set(augment.STYLES)
    out = tmp_path / 'aug_test'
    paths = augment.save_augmented_dataset(out, ds)
    assert all(Path(p).exists() for p in paths.values())
    assert len(augment.read_jsonl(paths['heldout_val'])) == len(ds['heldout'])


def test_augment_subject_guard_and_pushback_samples():
    prompt = augment.build_memory_prompt(MEMORY)
    assert '[MoEMem 长期记忆]' in prompt
    assert '用户' in prompt and '主语' in prompt
    assert '我的猫' in prompt and '我外婆' in prompt
    assert '坚持' in prompt and '认错' in prompt

    samples = augment.build_pushback_samples(count=6, seed=3)
    assert len(samples) == 6
    for row in samples:
        assert row['kind'] == 'memory' and row['split'] == 'train'
        assert row['style'] == 'pushback'
        assert row['memory_id'] == augment.PUSHBACK_MEMORY_ID
        assert row['memory'] and row['memory']['pinned'] is True
        assert row['sample_weight'] == 1.5
        # Pushback answers must politely hold the stored memory instead of
        # agreeing with the user's wrong claim.
        assert any(k in row['answer'] for k in ('没说错', '没记错', '没记混', '没跟别人搞混', '没瞎说', '记岔', '记的清', '记得清', '确实是', '明明'))
        assert '对不起' not in row['answer'] and '抱歉' not in row['answer']
        for bad in augment.ATTRIBUTION_FORBIDDEN_TERMS:
            assert bad not in row['answer']

    def chat_fn(messages, **options):
        return '答案'

    memories = [dict(MEMORY)]
    ds = augment.build_augmented_dataset(chat_fn, memories, queries_per_memory=6,
                                         generic_count=2, pushback_count=4, seed=9)
    assert len(ds['pushback']) == 4
    assert len(ds['train']) == len(ds['train_memory']) + len(ds['attribution']) + len(ds['pushback']) + len(ds['generic'])
    assert ds['settings']['pushback_count'] == 4


def test_augment_http_options_and_teacher_thinking_strip():
    captured = {}
    class Resp:
        status = 200
        def json(self):
            return {'choices': [{'message': {'content': '答案'}}]}
    def fake_request(method, url, payload, **kwargs):
        captured.update({'method': method, 'url': url, 'payload': payload, 'kwargs': kwargs})
        return Resp()
    old = augment.net.http_request
    augment.net.http_request = fake_request
    try:
        fn = augment.make_http_chat_fn('http://127.0.0.1:8081', 'k', model='m')
        answer = augment.teacher_answer(fn, MEMORY, '我几点起床？')
    finally:
        augment.net.http_request = old
    assert answer == '答案'
    p = captured['payload']
    assert captured['url'].endswith('/v1/chat/completions')
    assert p['moemem_context'] is False
    assert p['reasoning_effort'] == 'off'
    assert '[MoEMem 长期记忆]' in p['messages'][0]['content']


def test_parity_delta_comparison_thresholds():
    identical = {'a': -1.0, 'b': -2.0, 'c': -3.0, 'd': -4.0, 'e': -5.0, 'f': -6.0, 'g': -7.0, 'h': -8.0, 'i': -9.0, 'j': -10.0}
    comp = parity.compare_deltas(identical, identical)
    assert comp['cosine'] == pytest.approx(1.0)
    assert comp['top5_overlap'] == 1.0
    assert comp['top10_overlap'] == 1.0
    assert comp['passed'] is True
    other = {'f': 1.0, 'g': 2.0, 'h': 3.0, 'i': 4.0, 'j': 5.0}
    comp2 = parity.compare_deltas(identical, other)
    assert comp2['cosine'] < 0.7
    assert comp2['passed'] is False
    summary = parity.summarize_parity([comp, comp])
    assert summary['passed'] is True
    assert summary['mean_cosine'] == pytest.approx(1.0)
    bad_summary = parity.summarize_parity([comp, comp2])
    assert bad_summary['passed'] is False


def test_parity_probe_files_and_reload_sequence(tmp_path):
    seen = []
    def reload_fn(path):
        seen.append(Path(path).name)
        return {'ok': True}
    state = {'probe': False}
    def reload_fn2(path):
        seen.append(Path(path).name)
        state['probe'] = 'zero' not in Path(path).name
        return {'ok': True}
    reload_fn = reload_fn2
    def chat_fn(messages, **options):
        # Return positive delta for token a, negative for b after nonzero probe.
        assert options['logprobs'] is True and options['max_tokens'] == 1
        tokens = list('abcdefghij')
        top = []
        for i, tok in enumerate(tokens):
            delta = 0.0
            if state['probe'] and tok == 'a':
                delta = 1.0
            elif state['probe'] and tok == 'b':
                delta = -1.0
            top.append({'token': tok, 'logprob': -(i + 1.0) + delta})
        return {'choices': [{'logprobs': {'content': [{'top_logprobs': top}]}}]}
    pt_delta = {tok: (1.0 if tok == 'a' else -1.0 if tok == 'b' else 0.0) for tok in 'abcdefghij'}
    probe_path = tmp_path / 'parity_probe.safetensors'
    zero_path = tmp_path / 'parity_zero_probe.safetensors'
    res = parity.run_parity(prompts=['我几点起床？'], probe=probe_path, zero_probe=zero_path,
                            layers='0-1', rank=4, hidden=8, strata_chat_fn=chat_fn,
                            strata_reload_fn=reload_fn,
                            pt_deltas=[pt_delta], topk=10, pt_topk=10)
    assert seen == ['parity_zero_probe.safetensors', 'parity_probe.safetensors']
    assert probe_path.exists() and zero_path.exists()
    assert res['passed'] is True
    mf = load_memory_file(probe_path)
    assert mf.metadata['trainer'] == 'e2e-v3' and mf.metadata['activation'] == 'silu'
    zero = load_memory_file(zero_path)
    assert 'trainer' in zero.metadata
    extra = parity.make_probe_expert(layers='0-1', rank=4, hidden=8, seed=5)
    assert float(extra.gate_b.abs().max()) == 0.0
    assert float(extra.down.abs().max()) > 0.0 and float(extra.up.abs().max()) > 0.0


def test_parity_skip_threshold_must_be_zero(tmp_path):
    res = parity.run_parity(prompts=['q'], probe=tmp_path / 'p.safetensors', zero_probe=tmp_path / 'z.safetensors',
                            strata_chat_fn=lambda *a, **k: {}, strata_reload_fn=lambda p: None,
                            pt_deltas=[{'a': 1.0}], strata_deltas=[{'a': 1.0}], skip_threshold=1.0)
    assert res['passed'] is False and 'skip' in res['error']


def test_run_parity_loads_probe_into_student_expert(tmp_path):
    student, tokenizer = make_student(layers='0-1', rank=4, hidden=8)
    probe = tmp_path / 'probe.safetensors'
    res = parity.run_parity(
        prompts=['q'], probe=probe, zero_probe=tmp_path / 'zero.safetensors',
        layers='0-1', rank=4, hidden=8, student=student, tokenizer=tokenizer,
        strata_deltas=[{'a': 1.0}], topk=5, pt_topk=5,
    )
    assert 'summary' in res
    mf = load_memory_file(probe)
    expected = torch.from_numpy(mf.tensors['layers.0.down']).float()
    assert torch.allclose(student.expert.down[0].detach().cpu(), expected)
    assert float(student.expert.down.abs().max()) > 0.0


def test_e2e_expert_init_metadata_and_kl(tmp_path):
    student, tok = make_student(down_scale=0.02)
    expert = student.expert
    assert torch.count_nonzero(expert.gate_b) == 0
    assert torch.count_nonzero(expert.gate_w) == 0
    assert torch.count_nonzero(expert.up) > 0
    assert torch.count_nonzero(expert.down) > 0
    ids = torch.tensor([[2, 5, 6, 7]])
    logits, pen = student.forward_logits(ids, use_memory=True, capture_delta=True)
    assert logits.shape == (1, 4, 64)
    assert pen is not None and float(pen) > 0
    base = student.forward_logits(ids, use_memory=False)
    mem = student.forward_logits(ids, use_memory=True)
    assert not torch.allclose(base, mem)
    student.forward_logits(ids, use_memory=False)
    tvals = torch.tensor([[[-1.0, -2.0, -3.0, -4.0]]])
    tidx = torch.tensor([[[0, 1, 2, 3]]])
    same_logits = tvals.clone()
    assert float(kl_topk_loss(same_logits, tidx, tvals, temperature=2.0)) == pytest.approx(0.0, abs=1e-6)
    diff = torch.tensor([[[0.0, 0.0, 0.0, 0.0]]])
    assert float(kl_topk_loss(diff, tidx, tvals, temperature=2.0)) > 0
    out = tmp_path / 'expert_meta.safetensors'
    expert.save_trained(out, version='v1', base_model='tiny', epoch=1, metrics={'loss': 0.1})
    mf = load_memory_file(out)
    assert mf.metadata['trainer'] == 'e2e-v3'
    assert mf.metadata['activation'] == 'silu'
    assert mf.metadata['format'] == 'moemem-1'
    reloaded = E2EMemoryExpert(MemoryExpertConfig(layers=parse_layers('0-1'), rank=4, hidden=8))
    reloaded.load_safetensors(out)
    assert torch.allclose(reloaded.up, expert.up, atol=1e-2)


def test_hooks_inject_at_mixer_and_early_layers_no_grad():
    torch.manual_seed(3)
    model = TinyModel(vocab=64, hidden=8, layers=2)
    freeze_base(model)
    cfg = MemoryExpertConfig(layers=parse_layers('1-1'), rank=4, hidden=8)
    expert = E2EMemoryExpert(cfg)
    with torch.no_grad():
        expert.down.normal_(0, 0.05)
    student = E2EStudentModel(model, expert, device='cpu', compute_dtype=torch.float32,
                              autocast_enabled=False, early_no_grad=True)
    assert getattr(model.layers[0], '_moemem_v3_wrapped', False) is True
    assert not getattr(model.layers[1], '_moemem_v3_wrapped', False)
    ids = torch.tensor([[2, 4, 5, 6]])
    base = student.forward_logits(ids, use_memory=False)
    mem = student.forward_logits(ids, use_memory=True)
    assert not torch.allclose(base, mem)
    assert not student.hooks.attached
    # gradient reaches expert parameters only
    loss = mem.float().mean()
    loss.backward()
    assert expert.down.grad is not None and float(expert.down.grad.abs().max()) > 0
    assert all(p.grad is None for p in model.parameters())
    unwrap_early_layers(student._wrapped_early)
    assert not getattr(model.layers[0], '_moemem_v3_wrapped', False)


def test_keep_hooks_and_use_memory_false_detaches():
    torch.manual_seed(3)
    model = TinyModel(vocab=64, hidden=8, layers=2)
    freeze_base(model)
    cfg = MemoryExpertConfig(layers=parse_layers('1-1'), rank=4, hidden=8)
    expert = E2EMemoryExpert(cfg)
    with torch.no_grad():
        expert.down.normal_(0, 0.05)
    student = E2EStudentModel(model, expert, device='cpu', compute_dtype=torch.float32,
                              autocast_enabled=False, early_no_grad=True)
    ids = torch.tensor([[2, 4, 5, 6]])
    out, pen = student.forward_logits(ids, use_memory=True, capture_delta=True, keep_hooks=True)
    assert student.hooks.attached
    assert pen is not None
    (out.float().mean() + pen).backward()
    assert student.hooks.attached, 'hooks must survive backward replay for gradient checkpointing'
    assert expert.down.grad is not None and float(expert.down.grad.abs().max()) > 0
    student.forward_logits(ids, use_memory=False)
    assert not student.hooks.attached, 'running without memory must detach leftover hooks'
    student.hooks.detach()


def test_hook_never_moves_expert_parameters_during_forward():
    torch.manual_seed(5)
    model = TinyModel(vocab=64, hidden=8, layers=2)
    ids = torch.tensor([[2, 4, 5, 6]])
    baseline = model(ids).logits.clone()
    calls = []

    class DeviceGuardExpert:
        layers = [1]
        hidden = 8
        up = types.SimpleNamespace(device=torch.device('cuda:1'))

        def to(self, *args, **kwargs):
            raise AssertionError('hook must not move expert parameters during forward')

        def delta(self, x, layer_idx):
            calls.append((layer_idx, x.device))
            return torch.full_like(x, 0.25)

    hooks = MemoryHookManager(model, DeviceGuardExpert())
    hooks.attach()
    try:
        injected = model(ids).logits
    finally:
        hooks.detach()
    assert calls == [(1, torch.device('cpu'))]
    assert not torch.allclose(baseline, injected)


def test_e2e_settings_from_job_and_effective_epochs():
    s = E2ETrainSettings.from_job(
        {'learning_rate': 0.001, 'epochs': 12, 'max_epochs': 6, 'rank': 128, 'layers': '2-4', 'base_model': 'org/model', 'resume': True},
        engine={'memory_rank': 64, 'memory_layers': '20-35', 'base_model': 'eng/model'},
        train={'version': 'v7', 'trainer': 'e2e-v3'},
    )
    assert s.learning_rate == pytest.approx(0.001)
    assert s.rank == 128 and s.layers == '2-4' and s.base_model == 'org/model'
    assert s.version == 'v7' and s.resume is True
    assert s.effective_epochs() == 6
    d = s.to_dict()
    assert d['grad_accum'] == 8 and d['temperature'] == 2.0


def test_select_best_epoch_candidate_uses_blind_accuracy_and_rejects_leaks():
    candidates = [
        {'epoch': 3, 'path': 'ep3', 'ok': True, 'heldout_accuracy': 0.62, 'generic_accuracy': 0.95, 'contaminated': False},
        {'epoch': 4, 'path': 'ep4', 'ok': True, 'heldout_accuracy': 0.81, 'generic_accuracy': 0.92, 'contaminated': False},
        {'epoch': 5, 'path': 'ep5', 'ok': True, 'heldout_accuracy': 0.95, 'generic_accuracy': 0.99, 'contaminated': True},
        {'epoch': 6, 'path': 'ep6', 'ok': False, 'error': 'reload failed', 'heldout_accuracy': 0.99, 'contaminated': False},
        {'epoch': 7, 'path': 'ep7', 'ok': True, 'heldout_accuracy': 0.81, 'generic_accuracy': 0.93, 'contaminated': False},
    ]
    best = select_best_epoch_candidate(candidates)
    assert best is not None and best['epoch'] == 7 and best['path'] == 'ep7'
    assert select_best_epoch_candidate(candidates, require_uncontaminated=False)['epoch'] == 5
    assert select_best_epoch_candidate([candidates[2], candidates[3]]) is None
    s = E2ETrainSettings.from_job({'best_epoch_selection': True, 'best_epoch_start': 3})
    assert s.best_epoch_selection is True and s.best_epoch_start == 3


def test_tokenize_and_prepare_teacher_has_memory_student_bare():
    tok = TinyTokenizer()
    student, _ = make_student(layers='1-1', down_scale=0.01)
    row = {'kind': 'memory', 'memory_id': 'mem-1', 'query': '我几点起床？', 'answer': '六点半',
           'memory': MEMORY, 'sample_weight': 1.5}
    t = tokenize_sample(tok, row, max_seq_len=1024)
    teacher_text, student_text = tok.encoded[-3], tok.encoded[-2]
    assert '[MoEMem 长期记忆]' in teacher_text
    assert '[MoEMem 长期记忆]' not in student_text
    gen_row = {'kind': 'generic', 'query': '水的沸点？', 'answer': '100度'}
    g = tokenize_sample(tok, gen_row, max_seq_len=1024)
    assert '[MoEMem 长期记忆]' not in tok.encoded[-3]
    prepared = prepare_training_samples(student, tok, [row, gen_row], topk=8, max_seq_len=1024)
    assert len(prepared) == 2
    m, gs = prepared
    assert m['kind'] == 'memory' and gs['kind'] == 'generic'
    assert m['sample_weight'] == 1.5 and gs['sample_weight'] == 1.0
    assert m['teacher_indices'].shape[0] == len(m['answer_ids'])
    assert m['teacher_indices'].shape[1] == 8
    assert float(m['teacher_values'][-1, 0]) >= float(m['teacher_values'][-1, 1])
    # pinned weight scales memory loss by exactly 1.5
    trainer = E2ETrainer(student, tok, E2ETrainSettings(epochs=1, max_epochs=1))
    trainer.device = torch.device('cpu')
    loss_1, _ = trainer._sample_loss({**m, 'sample_weight': 1.0})
    loss_15, _ = trainer._sample_loss({**m, 'sample_weight': 1.5})
    assert float(loss_15.detach()) == pytest.approx(float(loss_1.detach()) * 1.5, rel=1e-5)


def test_e2e_trainer_trains_exports_and_resumes(tmp_path):
    tok = TinyTokenizer()
    student, _ = make_student(layers='0-1', down_scale=0.02)
    rows = [
        {'kind': 'memory', 'memory_id': 'mem-1', 'query': '我几点起床？', 'answer': '六点半',
         'memory': MEMORY, 'sample_weight': 1.5},
        {'kind': 'generic', 'query': '水的沸点？', 'answer': '100度', 'sample_weight': 1.0},
    ]
    held = [{'kind': 'memory', 'query': '我喝什么？', 'answer': '黑咖啡', 'memory': MEMORY}]
    settings = E2ETrainSettings(epochs=2, max_epochs=2, learning_rate=5e-4, grad_accum=2,
                                micro_batch_size=1, rank=4, layers='0-1', base_model='tiny',
                                version='v3', max_new_tokens=3, topk=8, seed=7,
                                early_stop_patience=5, min_epochs=1)
    out = tmp_path / 'memory.safetensors'
    ckpt = tmp_path / 'ckpt.safetensors'
    trainer = E2ETrainer(student, tok, settings)
    progresses = []
    outcome = trainer.train(rows, held, output_path=out, checkpoint_path=ckpt,
                            version='v3', progress_callback=lambda p: progresses.append(p))
    assert out.exists() and ckpt.exists()
    assert outcome.epochs == 2 and outcome.epochs_run == 2
    assert outcome.metrics['trainer'] == 'e2e-v3'
    assert outcome.metrics['epochs_run'] == 2
    assert outcome.metrics['heldout_accuracy'] in (0.0, 1.0)
    mf = load_memory_file(out)
    assert mf.metadata['trainer'] == 'e2e-v3' and mf.metadata['activation'] == 'silu'
    assert mf.metadata['version'] == 'v3'
    assert json.loads(mf.metadata['metrics'])['epochs_run'] == 2
    # gradients changed expert parameters
    assert torch.count_nonzero(student.expert.down) > 0
    # training leaves the base model in train mode so late-layer gradient
    # checkpointing stays active; dropout is zero so math is unchanged
    assert student.model.training is True
    assert any(p.epoch >= 1 for p in progresses)
    # resume from checkpoint
    student2, _ = make_student(layers='0-1', down_scale=0.0)
    trainer2 = E2ETrainer(student2, tok, E2ETrainSettings(epochs=1, max_epochs=1, grad_accum=2,
                                                   rank=4, layers='0-1', version='v3', resume=True,
                                                   max_new_tokens=2, topk=8, min_epochs=1, seed=7))
    out2 = tmp_path / 'memory2.safetensors'
    o2 = trainer2.train(rows, [], output_path=out2, checkpoint_path=ckpt, version='v3')
    assert o2.resumed is True
    assert out2.exists()


def test_evaluate_heldout_and_post_train_eval():
    tok = TinyTokenizer()
    student, _ = make_student(layers='0-1', down_scale=0.01)
    held = [{'kind': 'memory', 'memory_id': 'mem-1', 'query': '我几点起床？', 'answer': '六点半'}]
    ev = evaluate_heldout(student, tok, held, max_new_tokens=2, judge=lambda got, ref: True)
    assert ev['accuracy'] == 1.0 and ev['correct'] == 1 and ev['total'] == 1
    ev2 = evaluate_heldout(student, tok, held, max_new_tokens=2, judge=lambda got, ref: False)
    assert ev2['accuracy'] == 0.0
    assert judge_answer('答案是六点半', '六点半') is True
    assert judge_answer('完全无关', '六点半') is False
    assert normalize_text('  你好， World! ') == '你好world'
    calls = []
    def chat_fn(messages, **options):
        calls.append((messages, options))
        q = messages[-1]['content']
        if '沸点' in q:
            return '水的沸点是100度'
        if '起床' in q:
            return '你每天早上六点半起床'
        return '不知道'
    g_rows = [{'query': '水的沸点？', 'answer': '水的沸点是100度'}]
    res = post_train_eval_http(chat_fn, held, g_rows, threshold=0.8, max_tokens=16,
                               memory_terms=['六点半', '[MoEMem 长期记忆]'])
    assert res['passed'] is True and res['ok'] is True
    assert res['heldout_accuracy'] == 1.0 and res['generic_accuracy'] == 1.0
    assert res['contaminated'] is False and res['generic_ok'] is True
    assert all(o['moemem_context'] is False and o['reasoning_effort'] == 'off' for _, o in calls)
    assert all('[MoEMem 长期记忆]' not in m[0]['content'] for m, _ in calls)
    bad_chat = lambda messages, **o: '不知道'
    bad = post_train_eval_http(bad_chat, held, g_rows, threshold=0.8)
    assert bad['passed'] is False and bad['heldout_accuracy'] == 0.0
    leak_chat = lambda messages, **o: '水的沸点是100度 [MoEMem 长期记忆]' if '沸点' in messages[-1]['content'] else '你每天早上六点半起床'
    leak = post_train_eval_http(leak_chat, held, g_rows, threshold=0.8)
    assert leak['contaminated'] is True and leak['generic_ok'] is False and leak['passed'] is False


def test_extract_answer_topk_padding_and_masks():
    logits = torch.zeros(1, 5, 10)
    logits[0, 2, 7] = 5.0
    idx, val = extract_answer_topk(logits, prompt_len=3, n_answer=2, k=3)
    assert idx.shape == (2, 3) and val.shape == (2, 3)
    assert int(idx[0, 0]) == 7 and float(val[0, 0]) == 5.0
    idx2, val2 = extract_answer_topk(logits, prompt_len=5, n_answer=4, k=3)
    assert idx2.shape == (4, 3)
    assert torch.all(idx2[1:] == 0) and torch.all(torch.isinf(val2[1:]))


def test_e2e_memory_messages_and_prompt_lengths():
    row = {'kind': 'memory', 'query': '我几点起床？', 'answer': '六点半', 'memory': MEMORY}
    t = make_memory_messages(row, teacher=True)
    s = make_memory_messages(row, teacher=False)
    assert len(t) == 2 and t[0]['role'] == 'system' and '[MoEMem 长期记忆]' in t[0]['content']
    assert len(s) == 1 and s[0]['role'] == 'user'
    gr = {'kind': 'generic', 'query': 'q' }
    assert len(make_memory_messages(gr, teacher=True)) == 1
    tok = TinyTokenizer()
    ids = build_chat_prompt_ids(tok, s)
    assert isinstance(ids, list) and ids[0] == 2

def test_build_chat_prompt_ids_prefers_reasoning_off_kwargs():
    calls = []
    class TemplateTok:
        def encode(self, text, add_special_tokens=False):
            return [7, 8]
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            calls.append(dict(kw))
            return 'T' if kw.get('enable_thinking') is False else 'OTHER'
    tok = TemplateTok()
    ids = build_chat_prompt_ids(tok, [{'role': 'user', 'content': 'hi'}])
    assert ids == [7, 8] and calls == [{'enable_thinking': False}]
    calls2 = []
    class EffortTok(TemplateTok):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, reasoning_effort=None):
            calls2.append(reasoning_effort)
            return 'E' if reasoning_effort == 'off' else 'OTHER'
    assert build_chat_prompt_ids(EffortTok(), [{'role': 'user', 'content': 'hi'}]) == [7, 8]
    assert calls2 == ['off']  # enable_thinking attempt rejected, reasoning_effort fallback used


def test_generation_input_device_uses_embedding_weight_device():
    from moemem_trainer.e2e_model import generation_input_device
    class Emb:
        weight = types.SimpleNamespace(device=torch.device('cuda:1'))
    class FakeModel:
        def get_input_embeddings(self):
            return Emb()
    fallback = torch.device('cpu')
    assert generation_input_device(FakeModel(), fallback) == torch.device('cuda:1')
    class Broken:
        def get_input_embeddings(self):
            raise RuntimeError('boom')
    assert generation_input_device(Broken(), fallback) == fallback
    assert generation_input_device(TinyModel(), fallback) == fallback


def test_parity_delta_map_uses_only_common_tokens():
    base = {'a': -1.0, 'b': -2.0, 'c': -3.0}
    probe = {'a': -0.5, 'b': -2.5, 'x': -3.5}
    delta = parity._delta_map(base, probe, topk=2)
    assert set(delta) == {'a', 'b'}
    assert delta['a'] == pytest.approx(0.5) and delta['b'] == pytest.approx(-0.5)
    # a token outside the shared maps must not leak a -30 sentinel delta
    assert parity._delta_map(base, probe) == pytest.approx({'a': 0.5, 'b': -0.5})
    comp = parity.compare_deltas({'a': 0.5, 'b': -0.5}, {'a': 0.5, 'b': -0.5})
    assert comp['common_tokens'] == 2 and comp['cosine'] == pytest.approx(1.0)
    comp_union = parity.compare_deltas({'a': 0.5, 'b': -0.5, 'z': 9.0}, {'a': 0.5, 'b': -0.5})
    assert comp_union['common_tokens'] == 2 and comp_union['cosine'] < 0.7
    base2 = {'a': -1.0, 'b': -2.0}
    probe2 = {'a': -1.0, 'b': -2.0}
    assert parity._delta_map(base2, probe2) == {'a': 0.0, 'b': 0.0}


def test_ensure_safe_cuda_p2p_noop_without_multi_gpu(monkeypatch):
    from moemem_trainer.e2e_model import ensure_safe_cuda_p2p
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert ensure_safe_cuda_p2p() is False
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    assert ensure_safe_cuda_p2p() is False


def test_pipeline_v3_stops_strata_before_load_and_restarts_before_reload(tmp_path, monkeypatch):
    from moemem_trainer import pipeline as pl
    from moemem_trainer.runtime import Runtime

    events = []
    model_dir = tmp_path / 'fake-hf-model'
    model_dir.mkdir()
    ds_dir = tmp_path / 'dataset'
    ds_dir.mkdir()
    augment.save_augmented_dataset(ds_dir, {
        'train': [{'kind': 'memory', 'memory_id': 'm1', 'query': '我几点起床？', 'answer': '六点半', 'memory': MEMORY}],
        'heldout': [{'kind': 'memory', 'memory_id': 'm1', 'query': '我啥时候醒？', 'answer': '六点半', 'memory': MEMORY}],
        'generic': [{'kind': 'generic', 'query': '1+1?', 'answer': '2'}],
    })
    out_path = tmp_path / 'memory_v3.safetensors'
    ckpt_path = tmp_path / 'memory_v3_ckpt.safetensors'
    result_path = tmp_path / 'result.json'

    class FakeStrata:
        needs_restore = False
        def __init__(self, *args, **kwargs):
            pass
        def stop(self):
            self.needs_restore = True
            events.append('strata.stop')
        def start_normal(self, *, wait=True):
            self.needs_restore = False
            events.append(('strata.start_normal', wait))

    def fake_build_e2e_model(*args, **kwargs):
        events.append('build_e2e_model')
        student, _ = make_student(layers='0-1', rank=4, hidden=8, down_scale=0.0)
        return student, TinyTokenizer(), student.expert.config

    class FakeTrainer:
        def __init__(self, student, tokenizer, settings):
            self.student = student
            self.settings = settings
        def train(self, train_rows, heldout_rows, *, output_path, checkpoint_path, version, cancel_check=None, progress_callback=None):
            events.append('trainer.train')
            self.student.expert.save_trained(output_path, version=version, base_model='fake', epoch=1, metrics={'loss': 0.1})
            return types.SimpleNamespace(output=str(output_path), checkpoint=str(checkpoint_path), metrics={'loss': 0.1}, epochs=1, epochs_run=1, resumed=False)

    def fake_post_eval(chat_fn, heldout_rows, generic_rows, **kwargs):
        events.append('post_eval')
        return {'ok': True, 'passed': True, 'heldout_accuracy': 1.0, 'heldout_correct': 1, 'heldout_total': 1, 'generic_accuracy': 1.0, 'generic_total': 1, 'generic_ok': True, 'contaminated': False}

    monkeypatch.setattr(pl, 'StrataLifecycle', FakeStrata)
    monkeypatch.setattr('moemem_trainer.e2e_model.build_e2e_model', fake_build_e2e_model)
    monkeypatch.setattr('moemem_trainer.e2e_train.E2ETrainer', FakeTrainer)
    monkeypatch.setattr('moemem_trainer.e2e_train.post_train_eval_http', fake_post_eval)

    job = {
        'job_id': 'test-v3-lifecycle',
        'mode': 'train',
        'state_dir': str(tmp_path / 'state'),
        'result': str(result_path),
        'api': {'base_url': 'http://127.0.0.1:8081', 'model': 'fake'},
        'settings': {'trainer': 'e2e-v3', 'model_path': str(model_dir), 'layers': '0-1', 'rank': 4, 'epochs': 1},
        'train': {
            'trainer': 'e2e-v3',
            'version': 'v3',
            'output': str(out_path),
            'checkpoint': str(ckpt_path),
            'augmented_dataset': str(ds_dir),
            'memories': [MEMORY],
        },
    }
    pipe = pl.Pipeline(job, runtime=Runtime())
    monkeypatch.setattr(pipe, '_reload_weights', lambda p: (events.append('reload') or True, None))
    rc = pipe.run()
    assert rc == 0
    assert events == ['strata.stop', 'build_e2e_model', 'trainer.train', ('strata.start_normal', True), 'reload', 'post_eval']


def test_ensure_chat_template_prefers_checkpoint_then_package(tmp_path):
    from moemem_trainer.chat_template import ensure_chat_template
    class Tok:
        chat_template = None
    t = Tok()
    compat = tmp_path / 'tokenizer-compat'
    compat.mkdir()
    (compat / 'chat_template.jinja').write_text('{{ messages }}', encoding='utf-8')
    ensure_chat_template(t, tmp_path)
    assert t.chat_template == '{{ messages }}'
    t2 = Tok()
    empty = tmp_path / 'empty'
    empty.mkdir()
    ensure_chat_template(t2, empty)
    assert 'Reasoning effort' in t2.chat_template
    t3 = Tok()
    t3.chat_template = 'preset'
    ensure_chat_template(t3, tmp_path)
    assert t3.chat_template == 'preset'


def test_teacher_and_early_hidden_disk_cache(tmp_path):
    torch.manual_seed(42)
    model = TinyModel(vocab=64, hidden=8, layers=4)
    freeze_base(model)
    cfg = MemoryExpertConfig(layers=(2, 3), rank=4, hidden=8, base_model='tiny4', version='v3')
    expert = E2EMemoryExpert(cfg).to(torch.device('cpu'))
    student = E2EStudentModel(model, expert, device='cpu', compute_dtype=torch.float32, autocast_enabled=False)
    tok = TinyTokenizer()
    assert student.can_cache_early_hidden(2)

    rows = [
        {'kind': 'memory', 'memory_id': 'm1', 'query': '我几点起床？', 'answer': '六点半', 'memory': MEMORY},
        {'kind': 'generic', 'memory_id': '', 'query': '什么是光速？', 'answer': '每秒三十万公里'},
    ]
    t_dir = tmp_path / 'teacher_cache'
    h_dir = tmp_path / 'hidden_cache'
    samples1 = prepare_training_samples(
        student, tok, rows, topk=8, max_seq_len=128,
        teacher_cache_dir=t_dir, early_hidden_cache_dir=h_dir,
        cache_early_layers=True, start_layer=2, model_tag='tiny4',
    )
    assert len(samples1) == 2
    assert all('early_hidden' in s for s in samples1)
    assert len(list(t_dir.glob('*.pt'))) == 2
    assert len(list(h_dir.glob('*.pt'))) == 2

    # Forward from cached layer-2 hidden matches full model forward exactly.
    for s in samples1:
        with torch.no_grad():
            full_logits = student.forward_logits(s['student_ids'], use_memory=False)
            part_logits = student.forward_from_layer(s['early_hidden'].unsqueeze(0), 2, use_memory=False)
        assert torch.allclose(full_logits, part_logits, atol=1e-5)

    # Second prepare must hit both disk caches without touching forward_logits / forward_until_layer.
    def _boom(*a, **kw):
        raise AssertionError('should have hit disk cache')
    student.forward_logits = _boom
    student.forward_until_layer = _boom
    samples2 = prepare_training_samples(
        student, tok, rows, topk=8, max_seq_len=128,
        teacher_cache_dir=t_dir, early_hidden_cache_dir=h_dir,
        cache_early_layers=True, start_layer=2, model_tag='tiny4',
    )
    for s1, s2 in zip(samples1, samples2):
        assert torch.equal(s1['teacher_indices'], s2['teacher_indices'])
        assert torch.allclose(s1['teacher_values'], s2['teacher_values'], atol=1e-2)
        assert torch.equal(s1['early_hidden'], s2['early_hidden'])


def test_e2e_trainer_early_cache_micro_batch_and_release(tmp_path):
    torch.manual_seed(7)
    model = TinyModel(vocab=64, hidden=8, layers=4)
    freeze_base(model)
    cfg = MemoryExpertConfig(layers=(2, 3), rank=4, hidden=8, base_model='tiny4', version='v3')
    expert = E2EMemoryExpert(cfg).to(torch.device('cpu'))
    student = E2EStudentModel(model, expert, device='cpu', compute_dtype=torch.float32, autocast_enabled=False)
    tok = TinyTokenizer()
    train_rows = [
        {'kind': 'memory', 'memory_id': 'm1', 'query': '我几点起床？', 'answer': '六点半', 'memory': MEMORY},
        {'kind': 'memory', 'memory_id': 'm1', 'query': '早上起得早吗？', 'answer': '六点半起床', 'memory': MEMORY},
        {'kind': 'memory', 'memory_id': 'm1', 'query': '起床喝什么？', 'answer': '黑咖啡', 'memory': MEMORY},
        {'kind': 'generic', 'memory_id': '', 'query': '1+1=?', 'answer': '2'},
        {'kind': 'generic', 'memory_id': '', 'query': '地球是什么形状？', 'answer': '球形'},
    ]
    settings = E2ETrainSettings(
        epochs=3, max_epochs=3, min_epochs=3, learning_rate=5e-2,
        rank=4, layers='2-3', micro_batch_size=2, grad_accum=2, topk=8,
        cache_early_layers=True, gradient_checkpointing=False,
        release_early_layers_after_cache=True, eval_every_epochs=0,
        save_all_epochs=True,
        teacher_cache_dir=str(tmp_path / 'tc'),
        early_hidden_cache_dir=str(tmp_path / 'hc'),
    )
    trainer = E2ETrainer(student, tok, settings)
    out = tmp_path / 'mem_fast.safetensors'
    ckpt = tmp_path / 'mem_fast_ckpt.safetensors'
    res = trainer.train(train_rows, output_path=out, checkpoint_path=ckpt, version='v3')
    assert res.epochs_run == 3
    assert out.is_file() and (tmp_path / 'mem_fast_ckpt_ep3.safetensors').is_file()
    assert res.history[-1]['loss'] < res.history[0]['loss']
    # Early layers 0-1 were released after caching.
    assert isinstance(model.layers[0], nn.Identity) and isinstance(model.layers[1], nn.Identity)
