"""Project attention + caches vs full-sequence native attention, sliced to absolute positions."""
import pytest
import torch
import torch.nn.functional as F

from attention import scaled_dot_product_attention, scaled_dot_product_attention_gqa
from expand_kv import scaled_dot_product_attention_expanded_kv
from kv_cache import KVCache
from reference import DTYPES, causal_mask, native_fp64, random_qkv, tolerance
from static_cache_experiment import StaticKVCache

SEQ, LAYERS = 12, 3
HEADS = [(8, 8), (8, 4), (8, 2), (8, 1), (14, 14), (14, 7), (14, 2), (14, 1)]
CHUNKS = {"prefill": [12], "one_token": [1] * 12, "even": [4, 4, 4], "uneven": [5, 1, 3, 2, 1]}


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("chunks", CHUNKS.values(), ids=CHUNKS.keys())
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("q_heads,kv_heads", HEADS)
def test_cached_decoding_matches_native(q_heads, kv_heads, batch, chunks, dtype, check_close):
    assert sum(chunks) == SEQ
    for seed, head_dim in [(0, 8), (1, 16), (2, 64)]:
        layers = [
            random_qkv(100 * seed + layer, batch, q_heads, kv_heads, SEQ, head_dim, dtype) for layer in range(LAYERS)
        ]
        full = [native_fp64(*qkv, is_causal=True) for qkv in layers]
        dynamic = KVCache(LAYERS)
        static = StaticKVCache(LAYERS, batch, kv_heads, SEQ, head_dim, dtype, "cpu")
        start = 0
        for size in chunks:
            end = start + size
            for i, (q, k, v) in enumerate(layers):
                q_new, k_new, v_new = (x[:, :, start:end] for x in (q, k, v))
                k_all, v_all = dynamic.update(i, k_new, v_new)
                k_static, v_static = static.update(i, k_new, v_new, start)
                assert torch.equal(k_all, k[:, :, :end]) and torch.equal(v_all, v[:, :, :end])
                assert torch.equal(k_static, k_all) and torch.equal(v_static, v_all)

                expected, tol = full[i][:, :, start:end], tolerance(q, k, v)
                ours, _ = scaled_dot_product_attention_gqa(q_new, k_all, v_all, q_heads, kv_heads, causal=True)
                check_close(f"manual GQA attention, {dtype}", ours, expected, tol)
                mask = causal_mask(size, end, start)
                expanded = scaled_dot_product_attention_expanded_kv(q_new, k_all, v_all, attn_mask=mask)
                check_close(f"expanded-KV SDPA, {dtype}", expanded, expected, tol)
                native = F.scaled_dot_product_attention(q_new, k_all, v_all, attn_mask=mask, enable_gqa=True)
                check_close(f"native SDPA baseline, {dtype}", native, expected, tol)
            start = end
        assert all(dynamic.seq_len(i) == SEQ for i in range(LAYERS))


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("chunks", CHUNKS.values(), ids=CHUNKS.keys())
def test_single_head_3d_attention_matches_native(chunks, dtype, check_close):
    q, k, v = (x[:, 0] for x in random_qkv(0, 3, 1, 1, SEQ, 16, dtype))
    full, tol = native_fp64(q, k, v, is_causal=True), tolerance(q, k, v)
    cache, start = KVCache(1), 0
    for size in chunks:
        end = start + size
        out, _ = scaled_dot_product_attention(q[:, start:end], *cache.update(0, k[:, start:end], v[:, start:end]), causal=True)
        check_close(f"manual 3D attention, {dtype}", out, full[:, start:end], tol)
        start = end
