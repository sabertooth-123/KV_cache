"""Tiny randomly initialised Qwen2 models. Nothing is downloaded."""
import weakref

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

import batch_scaling
import cache_vs_no_cache
import context_scaling
import diagnose_4096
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


BENCHMARKS = [
    (batch_scaling, {"BATCH_SIZES": [1, 2], "SEQ_LEN": 8, "NUM_TRIALS": 2}, (NATIVE,)),
    (cache_vs_no_cache, {"CONTEXT_LENGTHS": [8], "NUM_TRIALS": 2}, (NATIVE,)),
    (context_scaling, {"CONTEXT_LENGTHS": [8, 12]}, (EXPANDED_KV,)),
    (diagnose_4096, {"SEQ_LEN": 8, "NUM_TRIALS": 2}, ()),
]


@pytest.mark.parametrize("script,sizes,args", BENCHMARKS, ids=[b[0].__name__ for b in BENCHMARKS])
def test_nothing_from_warm_up_survives_into_measurements(script, sizes, args, tmp_path, monkeypatch):
    """Runs the whole benchmark on CPU with a tiny model and a stand-in for torch.cuda."""
    Qwen2ForCausalLM(tiny_config()).save_pretrained(tmp_path)
    for name, value in {"MODEL_NAME": str(tmp_path), "DEVICE": "cpu", "NUM_NEW_TOKENS": 3, **sizes}.items():
        monkeypatch.setattr(script, name, value)

    outputs, unsynced, resets = [], [], []
    forward = Qwen2ForCausalLM.forward

    def checked_forward(self, *a, **k):
        assert torch.is_inference_mode_enabled() and not self.training
        out = forward(self, *a, **k)
        outputs.append(weakref.ref(out.logits))
        unsynced.append(1)
        return out

    def reset():
        assert outputs, "no warm-up ran before measuring"
        assert not unsynced, "peak memory reset before synchronizing"
        assert all(ref() is None for ref in outputs), "an earlier output is still alive"
        resets.append(1)

    monkeypatch.setattr(Qwen2ForCausalLM, "forward", checked_forward)
    monkeypatch.setattr(torch.cuda, "synchronize", unsynced.clear)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 0))
    script.main(*args)
    assert len(resets) >= 2


DECODERS = [
    cache_vs_no_cache.run_no_cache, diagnose_4096.run_no_cache,
    cache_vs_no_cache.run_with_cache, batch_scaling.run_with_cache, context_scaling.run_with_cache,
]


@pytest.mark.parametrize("decode_fn", DECODERS, ids=lambda f: f"{f.__module__}.{f.__name__}")
def test_decoding_releases_the_previous_logits(decode_fn, monkeypatch):
    model = Qwen2ForCausalLM(tiny_config()).eval()
    outputs, forward = [], Qwen2ForCausalLM.forward

    def checked_forward(self, *a, **k):
        assert all(ref() is None for ref in outputs), "previous logits are still alive"
        out = forward(self, *a, **k)
        outputs.append(weakref.ref(out.logits))
        return out

    monkeypatch.setattr(Qwen2ForCausalLM, "forward", checked_forward)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    result = decode_fn(model, torch.randint(0, VOCAB, (1, 6)), 4)
    assert len(outputs) == 4
    if decode_fn is not context_scaling.run_with_cache:  # returns the prefill logits shape, not timings
        assert len(result[1]) == 3


def test_benchmark_decoders_return_the_same_greedy_tokens(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    model = Qwen2ForCausalLM(tiny_config()).eval()
    prompt = torch.randint(0, VOCAB, (2, 6), generator=torch.Generator().manual_seed(0))
    uncached, cached = (f(model, prompt, 5)[2] for f in (cache_vs_no_cache.run_no_cache, cache_vs_no_cache.run_with_cache))
    assert uncached.shape == (2, 5) and torch.equal(uncached, cached)


def test_attention_can_be_switched_on_a_loaded_model(sdpa_calls):
    register_expanded_kv_attention()
    config = tiny_config()
    config._attn_implementation = NATIVE
    model = Qwen2ForCausalLM(config).eval()
    for name, expected in ((NATIVE, (2, True)), (EXPANDED_KV, (14, False)), (NATIVE, (2, True))):
        sdpa_calls.clear()
        model.set_attn_implementation(name)
        decode(model, torch.randint(0, VOCAB, (1, SEQ)), [SEQ])
        assert sdpa_calls == [expected] * 2
