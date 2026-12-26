import pytest
import torch
import torch.nn.functional as F

from expand_kv import expand_kv_heads
from expand_kv import scaled_dot_product_attention_expanded_kv as expanded_sdpa
from reference import causal_mask, native_fp64, random_qkv, tolerance

SEQ = 7
HEADS = [(8, 8), (8, 2), (8, 1), (14, 2)]


def masks():
    allowed = causal_mask(SEQ, SEQ, 0)
    additive = torch.zeros(SEQ, SEQ).masked_fill(~allowed, float("-inf"))
    return {"none": None, "bool": allowed, "additive": additive}


def as_fp64(mask):
    return mask.double() if mask is not None and mask.is_floating_point() else mask


@pytest.mark.parametrize("mask", masks().values(), ids=masks().keys())
@pytest.mark.parametrize("scale", [None, 0.3])
@pytest.mark.parametrize("q_heads,kv_heads", HEADS)
def test_4d_masks_and_scale(q_heads, kv_heads, scale, mask, check_close):
    q, k, v = random_qkv(0, 2, q_heads, kv_heads, SEQ, 16)
    k_before, v_before = k.clone(), v.clone()
    expected = native_fp64(q, k, v, attn_mask=as_fp64(mask), scale=scale)
    tol = tolerance(q, k, v) * max(1, (scale or 0) * 16**0.5)
    check_close("expanded-KV masks and scale", expanded_sdpa(q, k, v, attn_mask=mask, scale=scale), expected, tol)
    check_close("expanded-KV masks and scale", expanded_sdpa(q, k, v, mask, 0.0, False, scale=scale), expected, tol)
    assert k.shape[1] == v.shape[1] == kv_heads
    assert torch.equal(k, k_before) and torch.equal(v, v_before)


@pytest.mark.parametrize("q_heads,kv_heads", HEADS)
def test_is_causal(q_heads, kv_heads, check_close):
    q, k, v = random_qkv(1, 2, q_heads, kv_heads, SEQ, 16)
    out = expanded_sdpa(q, k, v, is_causal=True)
    check_close("expanded-KV is_causal", out, native_fp64(q, k, v, attn_mask=causal_mask(SEQ, SEQ, 0)), tolerance(q, k, v))


@pytest.mark.parametrize("q_heads,kv_heads", HEADS)
def test_dropout_matches_native_gqa(q_heads, kv_heads):
    q, k, v = random_qkv(2, 2, q_heads, kv_heads, SEQ, 16)
    outs = []
    for fn in (lambda: expanded_sdpa(q, k, v, None, 0.5), lambda: F.scaled_dot_product_attention(q, k, v, None, 0.5, enable_gqa=True)):
        torch.manual_seed(0)
        outs.append(fn())
    assert torch.allclose(*outs, atol=tolerance(q, k, v))
    assert not torch.allclose(outs[0], expanded_sdpa(q, k, v), atol=1e-2)


@pytest.mark.parametrize("mask", [None, causal_mask(6, 3, 0)], ids=["none", "bool"])
def test_3d_inputs_go_to_native_unchanged(mask):
    # Batch 2, 6 queries, 3 keys: the old wrapper mistook 6 and 3 for head counts.
    q, k = torch.randn(2, 6, 8), torch.randn(2, 3, 8)
    assert torch.equal(expanded_sdpa(q, k, k, mask), F.scaled_dot_product_attention(q, k, k, mask))


def test_mha_is_not_copied():
    q, k, v = random_qkv(0, 1, 8, 8, SEQ, 16)
    k_out, v_out = expand_kv_heads(q, k, v)
    assert k_out is k and v_out is v


@pytest.mark.parametrize("q_heads,k_heads,v_heads", [(8, 3, 3), (14, 4, 4), (2, 8, 8), (8, 0, 0), (8, 2, 4)])
def test_invalid_head_counts_are_rejected(q_heads, k_heads, v_heads):
    q, k, v = (torch.randn(1, h, SEQ, 16) for h in (q_heads, k_heads, v_heads))
    with pytest.raises(ValueError):
        expanded_sdpa(q, k, v)
