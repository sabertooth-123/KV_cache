"""Tiny randomly initialised Qwen2 models. Nothing is downloaded."""
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

import batch_scaling
import cache_vs_no_cache
import context_scaling
from expand_kv import EXPANDED_KV, NATIVE, register_expanded_kv_attention

VOCAB, SEQ = 64, 10
# FP32 rounding through two layers; the random model's logits are well below 1.
TOL = 1e-6


def tiny_config(q_heads=14, kv_heads=2):
    return Qwen2Config(
        vocab_size=VOCAB, hidden_size=q_heads * 4, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=q_heads, num_key_value_heads=kv_heads, max_position_embeddings=64,
        bos_token_id=None, eos_token_id=None,
    )


@pytest.fixture
def sdpa_calls(monkeypatch):
    """Record (KV heads, enable_gqa) for each call that reaches PyTorch."""
    calls, native = [], F.scaled_dot_product_attention

    def spy(query, key, value, *args, **kwargs):
        calls.append((key.shape[1], kwargs.get("enable_gqa", False)))
        return native(query, key, value, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    return calls


@pytest.fixture(params=[(14, 14), (14, 2), (14, 1)], ids=["MHA", "GQA", "MQA"])
def models(request):
    register_expanded_kv_attention()
    torch.manual_seed(0)
    base = Qwen2ForCausalLM(tiny_config(*request.param)).eval()
    result = {}
    for name in ("eager", NATIVE, EXPANDED_KV):
        config = tiny_config(*request.param)
        config._attn_implementation = name
        result[name] = Qwen2ForCausalLM(config).eval()
        result[name].load_state_dict(base.state_dict())
        assert result[name].config._attn_implementation == name
    return result, request.param


def decode(model, ids, chunks, attention_mask=None):
    past, start, logits = None, 0, []
    with torch.inference_mode():
        for size in chunks:
            end = start + size
            mask = None if attention_mask is None else attention_mask[:, :end]
            out = model(ids[:, start:end], past_key_values=past, attention_mask=mask, use_cache=True)
            past, start = out.past_key_values, end
            logits.append(out.logits)
    return torch.cat(logits, dim=1), past


@pytest.mark.parametrize("chunks", [[10], [1] * 10, [4, 1, 3, 2]], ids=["prefill", "one_token", "uneven"])
@pytest.mark.parametrize("padded", [False, True])
def test_expanded_matches_native_and_eager(models, chunks, padded, check_close):
    models, (_, kv_heads) = models
    ids = torch.randint(0, VOCAB, (2, SEQ), generator=torch.Generator().manual_seed(1))
    mask = torch.ones(2, SEQ, dtype=torch.long)
    if padded:
        mask[0, :3] = 0
    real = mask.bool()
    reference, _ = decode(models["eager"], ids, [SEQ], mask)
    for name in (NATIVE, EXPANDED_KV):
        logits, past = decode(models[name], ids, chunks, mask if padded else None)
        check_close(f"tiny Qwen2 {name} vs eager", logits[real], reference[real], TOL)
        for layer in past.layers:  # the stored cache stays compact
            assert layer.keys.shape[1] == layer.values.shape[1] == kv_heads


def test_selection_is_per_model(models, sdpa_calls):
    models, (q_heads, kv_heads) = models
    ids = torch.randint(0, VOCAB, (1, SEQ))
    for name, expected in ((EXPANDED_KV, (q_heads, False)), (NATIVE, (kv_heads, q_heads != kv_heads))):
        sdpa_calls.clear()
        decode(models[name], ids, [SEQ])
        assert sdpa_calls == [expected] * 2


@pytest.mark.parametrize("script", [batch_scaling, cache_vs_no_cache, context_scaling], ids=lambda m: m.__name__)
@pytest.mark.parametrize("attn,expected", [(NATIVE, (2, True)), (EXPANDED_KV, (14, False))])
def test_benchmarks_run_the_selected_attention(script, attn, expected, sdpa_calls, tmp_path, monkeypatch, capsys):
    Qwen2ForCausalLM(tiny_config()).save_pretrained(tmp_path)
    monkeypatch.setattr(script, "MODEL_NAME", str(tmp_path))
    monkeypatch.setattr(script, "DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    model = script.load_model(attn)
    assert repr(attn) in capsys.readouterr().out
    script.run_with_cache(model, torch.randint(0, VOCAB, (1, 6)), 3)
    # 2 layers x (prefill + 2 decode steps). Prefill has no mask, so native uses GQA mode throughout.
    assert sdpa_calls == [expected] * 6
