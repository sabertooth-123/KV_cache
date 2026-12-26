import pytest
import torch
import torch.nn.functional as F

import precision_perplexity
import test_kv_cache as toy

BOTH = pytest.mark.parametrize("generate", [toy.generate_no_cache, toy.generate_with_cache])


@pytest.fixture(params=[0, 1, 2])
def seed(request, monkeypatch):
    """Fresh toy weights per seed."""
    g = torch.Generator().manual_seed(request.param)
    for name in ("W_Q", "W_K", "W_V", "W_OUT", "EMBED"):
        monkeypatch.setattr(toy, name, torch.randn(getattr(toy, name).shape, generator=g))
    return request.param


def native_generate(ids, num_new_tokens):
    logits = []
    for _ in range(num_new_tokens):
        x = toy.EMBED[ids].double()
        q, k, v = (x @ w.double() for w in (toy.W_Q, toy.W_K, toy.W_V))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)[:, -1] @ toy.W_OUT.double()
        logits.append(out)
        ids = torch.cat([ids, out.argmax(-1, keepdim=True)], dim=1)
    return ids, logits


@pytest.mark.parametrize("num_new_tokens", [0, 1, 2, 5, 16, 32])
@pytest.mark.parametrize("prompt_len", [1, 3, 9])
@pytest.mark.parametrize("batch", [1, 3])
def test_generators_match_each_other_and_native(seed, batch, prompt_len, num_new_tokens, check_close):
    g = torch.Generator().manual_seed(seed)
    prompt = torch.randint(0, toy.VOCAB_SIZE, (batch, prompt_len), generator=g)
    expected_ids, expected_logits = native_generate(prompt, num_new_tokens)
    results = {f.__name__: f(prompt, num_new_tokens) for f in (toy.generate_no_cache, toy.generate_with_cache)}

    for name, (ids, logits) in results.items():
        assert ids.shape == (batch, prompt_len + num_new_tokens)
        assert len(logits) == num_new_tokens
        assert torch.equal(ids[:, :prompt_len], prompt)
        assert torch.equal(ids, expected_ids)
        for step in range(num_new_tokens):
            # These weights give logits in the hundreds, so compare relative to their size.
            size = expected_logits[step].abs().max()
            check_close(f"{name} vs native (relative)", logits[step] / size, expected_logits[step] / size, 1e-5)


@BOTH
def test_zero_tokens_does_no_model_work(generate, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("attention ran for zero new tokens")

    monkeypatch.setattr(toy, "scaled_dot_product_attention", fail)
    prompt = torch.tensor([[1, 2, 3]])
    ids, logits = generate(prompt, 0)
    assert torch.equal(ids, prompt)
    assert logits == []


@BOTH
def test_negative_token_count_is_rejected(generate):
    with pytest.raises(ValueError, match="non-negative"):
        generate(torch.tensor([[1, 2, 3]]), -1)


def test_perplexity_reference_generator_follows_the_same_contract():
    prompt = torch.tensor([[1, 2, 3]])
    ids, logprobs = precision_perplexity.generate_fp16_reference(None, prompt, 0)  # model=None: must not be called
    assert torch.equal(ids, prompt) and logprobs == []
    with pytest.raises(ValueError, match="non-negative"):
        precision_perplexity.generate_fp16_reference(None, prompt, -1)
