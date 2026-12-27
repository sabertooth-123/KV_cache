"""Opt-in attention that expands compact GQA/MQA keys and values to the query-head count.

On CUDA, PyTorch 2.6 supports GQA (unequal head counts) in Flash Attention and in the math backend,
which builds the full S x S attention matrix. Builds without Flash Attention, such as the Windows
build used for this project's benchmarks, are left with the math backend. Expansion gives equal head
counts, so other kernels can be used, but it allocates temporary K,V copies, so measure memory rather
than assuming it always wins.

Importing this module changes nothing. Either call the helper directly, or call
register_expanded_kv_attention() and load a model with attn_implementation=EXPANDED_KV.
"""
from types import SimpleNamespace

import torch.nn.functional as F

NATIVE = "sdpa"
EXPANDED_KV = "sdpa_expanded_kv"


def expand_kv_heads(query, key, value):
    """Repeat each KV head for its group of query heads. The inputs are left unchanged."""
    q_heads, kv_heads = query.shape[1], key.shape[1]
    if value.shape[1] != kv_heads:
        raise ValueError(f"key has {kv_heads} heads but value has {value.shape[1]}")
    if q_heads == kv_heads:
        return key, value
    if kv_heads == 0 or q_heads < kv_heads or q_heads % kv_heads:
        raise ValueError(f"{q_heads} query heads is not a multiple of {kv_heads} KV heads")
    n_rep = q_heads // kv_heads
    return key.repeat_interleave(n_rep, dim=1), value.repeat_interleave(n_rep, dim=1)


def scaled_dot_product_attention_expanded_kv(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False
):
    """Same signature as F.scaled_dot_product_attention.

    4D (batch, heads, seq, dim) inputs with fewer KV heads are expanded first. Everything else,
    including 3D inputs and ordinary MHA, goes to PyTorch as is.
    """
    if query.dim() == key.dim() == value.dim() == 4 and query.shape[1] != key.shape[1]:
        key, value = expand_kv_heads(query, key, value)
        enable_gqa = False
    return F.scaled_dot_product_attention(
        query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa
    )


def register_expanded_kv_attention():
    """Make EXPANDED_KV available to Transformers models. Only models that ask for it use it."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    def forward(module, query, key, value, attention_mask, **kwargs):
        key, value = expand_kv_heads(query, key, value)
        # sdpa_attention_forward would expand again if it saw module.num_key_value_groups.
        module = SimpleNamespace(is_causal=getattr(module, "is_causal", True))
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register(EXPANDED_KV, forward)
    # Without its own mask entry, Transformers silently passes attention_mask=None.
    AttentionMaskInterface.register(EXPANDED_KV, sdpa_mask)
