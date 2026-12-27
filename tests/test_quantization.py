import pytest
import torch

from precision_perplexity import load_dequantized, measure_int8_scheme_bytes, quantize_dequantize_int8
from quantization import append_quantized, dequantize_int8, quantize_int8, quantize_int8_per_token, tensor_bytes
from reference import DTYPES

BOTH = pytest.mark.parametrize("quantize", [quantize_int8, quantize_int8_per_token])
ALL_DTYPES = pytest.mark.parametrize("dtype", DTYPES, ids=str)


def check_round_trip(x, quantize, check_close=None):
    x_int8, scale = quantize(x)
    assert x_int8.dtype == torch.int8 and x_int8.shape == x.shape
    assert scale.dtype == torch.float32
    assert torch.isfinite(scale).all() and (scale > 0).all()
    assert torch.isfinite(x.float() / scale).all()
    out = dequantize_int8(x_int8, scale, x.dtype)
    assert out.dtype == x.dtype and torch.isfinite(out).all()
    # Rounding is off by at most scale / 2. Everything else is relative: FP32 arithmetic
    # and the final conversion back to x.dtype (plus its smallest subnormal step).
    info = torch.finfo(x.dtype)
    absmax = 127 * scale.double()
    bound = scale.double() * 0.5 + 2 * info.eps * absmax + info.tiny * info.eps
    error = (out.double() - x.double()).abs()
    assert (error <= bound).all(), f"{(error / bound).max().item():.3f} x bound"
    if check_close:
        ratio = error / scale.double()
        check_close(f"INT8 error in units of scale, {x.dtype}", ratio, torch.zeros_like(ratio), float("inf"))
    return out


@BOTH
@ALL_DTYPES
@pytest.mark.parametrize("magnitude", [1.0, 1e-3, 100.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_random_inputs(quantize, dtype, magnitude, seed, check_close):
    x = torch.randn(2, 3, 5, 64, generator=torch.Generator().manual_seed(seed)) * magnitude
    check_round_trip(x.to(dtype), quantize, check_close)


@ALL_DTYPES
def test_largest_value_maps_to_127_per_tensor(dtype):
    x = torch.randn(1, 2, 3, 8, generator=torch.Generator().manual_seed(0)).clamp(-3, 3).to(dtype)
    x[0, 1, 2, 5] = -10.0
    x_int8, _ = quantize_int8(x)
    assert x_int8[0, 1, 2, 5] == -127
    assert (x_int8.int().abs() == 127).sum() == 1  # nothing else reaches the limit


@ALL_DTYPES
def test_largest_value_maps_to_127_per_token(dtype):
    x = torch.randn(1, 2, 3, 8, generator=torch.Generator().manual_seed(0)).clamp(-3, 3)
    x[..., 5] = torch.tensor([[10.0, -10.0, 10.0], [-10.0, 10.0, -10.0]])
    x = x * torch.tensor([0.01, 1.0, 100.0]).view(3, 1)  # every token has its own magnitude
    x_int8, _ = quantize_int8_per_token(x.to(dtype))
    assert x_int8[0, :, :, 5].tolist() == [[127, -127, 127], [-127, 127, -127]]
    assert ((x_int8.int().abs() == 127).sum(dim=-1) == 1).all()


@BOTH
@ALL_DTYPES
def test_all_zero(quantize, dtype):
    x = torch.zeros(1, 2, 3, 8, dtype=dtype)
    x_int8, scale = quantize(x)
    assert (x_int8 == 0).all() and (scale == 1).all()
    assert (check_round_trip(x, quantize) == 0).all()


@BOTH
@pytest.mark.parametrize("value", [1e-6, 1e-5, 6e-8])  # 6e-8 is FP16's smallest subnormal
def test_tiny_nonzero_fp16_survives(quantize, value):
    x = torch.full((1, 1, 2, 64), value, dtype=torch.float16)
    x[..., ::2] *= -1
    assert (x != 0).all()
    assert torch.equal(check_round_trip(x, quantize), x)


@BOTH
def test_tiny_fp32_and_bf16_do_not_divide_by_zero(quantize):
    # 1e-44 / 127 is zero even in FP32.
    for dtype, value in [(torch.float32, 1e-37), (torch.float32, 1e-44), (torch.bfloat16, 1e-37), (torch.bfloat16, 1e-40)]:
        x = torch.full((1, 1, 1, 8), value, dtype=dtype)
        assert (x != 0).all()
        check_round_trip(x, quantize)


def test_mixed_zero_tiny_and_normal_tokens():
    x = torch.zeros(1, 1, 3, 4, dtype=torch.float16)
    x[0, 0, 1] = torch.tensor([1e-6, -1e-6, 0, 1e-6])
    x[0, 0, 2] = torch.tensor([1.0, -2.0, 0, 2.0])
    out = check_round_trip(x, quantize_int8_per_token)
    assert torch.equal(out[0, 0, :2], x[0, 0, :2])
    assert torch.equal(out.sign(), x.sign())


@BOTH
@ALL_DTYPES
def test_largest_finite_values_do_not_overflow(quantize, dtype):
    limit = torch.finfo(dtype).max
    x = torch.tensor([limit, -limit, limit / 2, 0.0], dtype=dtype).view(1, 1, 1, 4)
    out = check_round_trip(x, quantize)
    assert torch.equal(out.sign(), x.sign())


@pytest.mark.parametrize("dtype,expected", [(torch.float16, 128 / 68), (torch.float32, 256 / 68)], ids=str)
def test_storage_includes_real_scale_size(dtype, expected):
    k, v = torch.randn(2, 1, 2, 10, 64).to(dtype)
    store = append_quantized(None, k, v)
    k_int8, k_scale, *_ = store
    assert (k_int8.element_size(), k_scale.element_size()) == (1, 4)
    assert tensor_bytes(k_int8[0, 0, 0], k_scale[0, 0, 0]) == 68
    compressed, original = measure_int8_scheme_bytes([store, store], dtype)
    assert compressed == 2 * tensor_bytes(*store) == 2 * 2 * 20 * 68
    assert original == 2 * tensor_bytes(k, v)
    assert original / compressed == pytest.approx(expected)


def test_appending_never_changes_stored_tokens():
    g = torch.Generator().manual_seed(0)
    k, v = torch.randn(2, 1, 2, 8, 16, generator=g).half()
    store = append_quantized(None, k[:, :, :3], v[:, :, :3])
    for pos in range(3, 8):
        before = [t.clone() for t in store]
        # A much larger new token must not rescale the old ones.
        store = append_quantized(store, k[:, :, pos:pos + 1] * 50, v[:, :, pos:pos + 1] * 50)
        for old, new in zip(before, store, strict=True):
            assert new.shape[2] == pos + 1
            assert torch.equal(new[:, :, :pos], old)


def test_cache_layers_keep_the_model_dtype():
    class Layer:
        keys, values = torch.randn(2, 1, 2, 4, 8).half()

    load_dequantized(Layer, append_quantized(None, Layer.keys, Layer.values))
    assert Layer.keys.dtype == Layer.values.dtype == torch.float16
    assert quantize_dequantize_int8(Layer.keys).dtype == torch.float16
