import pytest
import torch

from kv_cache import KVCache


def rand(*shape):
    return torch.randn(shape)


def filled(shape):
    cache = KVCache(2)
    for layer in range(2):
        cache.update(layer, rand(*shape), rand(*shape))
    return cache


REJECTED_4D = {  # the cache holds (1, 2, 3, 4) in both layers
    "V wrong head_dim (reported bug)": (0, rand(1, 2, 3, 4), rand(1, 2, 3, 5), ValueError),
    "K wrong head_dim": (0, rand(1, 2, 1, 5), rand(1, 2, 1, 4), ValueError),
    "V longer than K": (0, rand(1, 2, 1, 4), rand(1, 2, 2, 4), ValueError),
    "wrong batch": (0, rand(2, 2, 1, 4), rand(2, 2, 1, 4), ValueError),
    "wrong head count": (0, rand(1, 1, 1, 4), rand(1, 1, 1, 4), ValueError),
    "3D into a 4D cache": (0, rand(1, 1, 4), rand(1, 1, 4), ValueError),
    "only V is 3D": (0, rand(1, 2, 1, 4), rand(2, 1, 4), ValueError),
    "2D": (0, rand(1, 4), rand(1, 4), ValueError),
    "V dtype differs from K": (0, rand(1, 2, 1, 4), rand(1, 2, 1, 4).half(), ValueError),
    "both dtypes differ from cache": (0, rand(1, 2, 1, 4).half(), rand(1, 2, 1, 4).half(), ValueError),
    "V on another device": (0, rand(1, 2, 1, 4), rand(1, 2, 1, 4).to("meta"), ValueError),
    "both on another device": (0, rand(1, 2, 1, 4).to("meta"), rand(1, 2, 1, 4).to("meta"), ValueError),
    "negative layer": (-1, rand(1, 2, 1, 4), rand(1, 2, 1, 4), IndexError),
    "layer too large": (2, rand(1, 2, 1, 4), rand(1, 2, 1, 4), IndexError),
}


def assert_same_objects(cache, before):
    # Dynamic updates replace tensors, so an unchanged cache still holds the very same objects.
    assert all(a is b for a, b in zip(before, cache.k_cache + cache.v_cache, strict=True))


@pytest.mark.parametrize("layer,k,v,error", REJECTED_4D.values(), ids=REJECTED_4D.keys())
def test_rejected_update_changes_nothing(layer, k, v, error):
    cache = filled((1, 2, 3, 4))
    before = cache.k_cache + cache.v_cache
    values = [t.clone() for t in before]
    with pytest.raises(error):
        cache.update(layer, k, v)
    assert_same_objects(cache, before)
    assert all(torch.equal(a, b) for a, b in zip(before, values, strict=True))
    k_all, v_all = cache.update(0, rand(1, 2, 1, 4), rand(1, 2, 1, 4))  # still usable
    assert k_all.shape == v_all.shape == (1, 2, 4, 4)


def test_rejected_first_update_leaves_the_layer_empty():
    cache = KVCache(1)
    with pytest.raises(ValueError):
        cache.update(0, rand(1, 2, 3, 4), rand(1, 2, 2, 4))
    assert cache.k_cache == cache.v_cache == [None] and cache.seq_len(0) == 0


def test_failure_while_building_v_changes_nothing(monkeypatch):
    cache = filled((1, 2, 3, 4))
    before, cat, calls = cache.k_cache + cache.v_cache, torch.cat, []

    def cat_failing_on_v(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory")
        return cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", cat_failing_on_v)
    with pytest.raises(RuntimeError, match="out of memory"):
        cache.update(0, rand(1, 2, 1, 4), rand(1, 2, 1, 4))
    assert_same_objects(cache, before)


@pytest.mark.parametrize("prefix", [(2,), (2, 3)], ids=["3D", "4D"])
@pytest.mark.parametrize("value_dim", [4, 6])
def test_valid_updates_append(prefix, value_dim):
    k, v = rand(*prefix, 5, 4), rand(*prefix, 5, value_dim)
    cache = KVCache(1)
    k_all, v_all = cache.update(0, k[..., :2, :], v[..., :2, :])
    assert k_all.data_ptr() == k.data_ptr() and v_all.data_ptr() == v.data_ptr()  # prefill is not copied
    for end in (3, 5):
        start = cache.seq_len(0)
        k_all, v_all = cache.update(0, k[..., start:end, :], v[..., start:end, :])
        assert torch.equal(k_all, k[..., :end, :]) and torch.equal(v_all, v[..., :end, :])
