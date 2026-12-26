"""Symmetric INT8 quantization for FP16, BF16 or FP32 K,V tensors with finite values.

Scales are computed and stored in FP32, because absmax / 127 can underflow to zero in FP16.
"""
import torch


def _quantize(x, absmax):
    # The clamp keeps x / scale finite when absmax / 127 would be subnormal or zero in FP32.
    scale = (absmax / 127.0).clamp(min=torch.finfo(torch.float32).tiny)
    scale = scale.masked_fill(absmax == 0, 1.0)  # all-zero input: any nonzero scale reconstructs it
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale


def quantize_int8(x):
    """One scale for the whole tensor."""
    x = x.float()
    return _quantize(x, x.abs().amax())


def quantize_int8_per_token(x):
    """x: (batch, heads, seq_len, head_dim). One scale per head and position."""
    x = x.float()
    return _quantize(x, x.abs().amax(dim=-1, keepdim=True))


def dequantize_int8(x_int8, scale, dtype):
    """Multiply in FP32, then saturate instead of overflowing to Inf when converting to dtype."""
    limit = torch.finfo(dtype).max
    return (x_int8.float() * scale).clamp(-limit, limit).to(dtype)


def append_quantized(store, k_new, v_new):
    """Quantize only the new tokens and append them; stored tokens are never re-quantized.

    store: None or (k_int8, k_scale, v_int8, v_scale). Returns the extended store.
    """
    new = (*quantize_int8_per_token(k_new), *quantize_int8_per_token(v_new))
    if store is None:
        return new
    return tuple(torch.cat([old, added], dim=2) for old, added in zip(store, new))


def tensor_bytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors)
