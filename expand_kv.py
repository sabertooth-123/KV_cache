import torch.nn.functional as F

_sdpa = F.scaled_dot_product_attention


def _sdpa_expanded(query, key, value, **kwargs):
    # The fused kernels need equal head counts; otherwise PyTorch falls back to the
    # math kernel, which builds the full S x S attention matrix.
    n_rep = query.shape[1] // key.shape[1]
    if n_rep > 1:
        key = key.repeat_interleave(n_rep, dim=1)
        value = value.repeat_interleave(n_rep, dim=1)
        kwargs.pop("enable_gqa", None)
    return _sdpa(query, key, value, **kwargs)


F.scaled_dot_product_attention = _sdpa_expanded
