"""References built only from PyTorch's native attention, independent of the project's code."""
import torch
import torch.nn.functional as F

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def causal_mask(q_len, k_len, start):
    """True = may attend. Row i is absolute position start + i."""
    positions = torch.arange(start, start + q_len)
    return positions[:, None] >= torch.arange(k_len)[None, :]


def native_fp64(q, k, v, **kwargs):
    """Native SDPA in FP64, with KV heads mapped to query heads by plain indexing."""
    q, k, v = q.double(), k.double(), v.double()
    if q.dim() == 4:
        groups = torch.arange(q.shape[1]) * k.shape[1] // q.shape[1]
        k, v = k[:, groups], v[:, groups]
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def tolerance(q, k, v):
    """First-order rounding bound for q, k, v's own dtype.

    Each score is rounded to within about eps * |score|. Shifting scores by d moves a softmax
    average of v by at most 2 * d * max|v|; softmax and the final sum add a few eps * max|v|.
    """
    groups = 1 if q.dim() == 3 else q.shape[1] // k.shape[1]
    keys = k.double() if groups == 1 else k.double().repeat_interleave(groups, dim=1)
    max_score = (q.double() @ keys.transpose(-2, -1)).abs().max().item() / q.shape[-1] ** 0.5
    return 2 * torch.finfo(q.dtype).eps * (1 + max_score) * v.double().abs().max().item()


def random_qkv(seed, batch, q_heads, kv_heads, seq, head_dim, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, q_heads, seq, head_dim, generator=g)
    k = torch.randn(batch, kv_heads, seq, head_dim, generator=g)
    v = torch.randn(batch, kv_heads, seq, head_dim, generator=g)
    return q.to(dtype), k.to(dtype), v.to(dtype)
