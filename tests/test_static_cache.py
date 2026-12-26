import pytest
import torch

from kv_cache import KVCache
from static_cache_experiment import StaticKVCache

LAYERS, BATCH, HEADS, CAPACITY, DIM = 3, 2, 2, 6, 4


def kv(seq, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(BATCH, HEADS, seq, DIM, generator=g) for _ in range(2))


def snapshot(cache):
    return [t.clone() for t in cache.k_cache + cache.v_cache]


@pytest.fixture
def cache():
    """Every layer holds 4 of 6 positions."""
    c = StaticKVCache(LAYERS, BATCH, HEADS, CAPACITY, DIM, torch.float32, "cpu")
    for layer in range(LAYERS):
        c.update(layer, *kv(4, seed=layer), 0)
    return c


K, V = kv(1)
REJECTED = {
    "negative start": (0, K, V, -1, ValueError),
    "negative start, whole chunk before 0": (0, *kv(2), -2, ValueError),
    "negative layer": (-1, K, V, 4, IndexError),
    "layer too large": (LAYERS, K, V, 4, IndexError),
    "single-token overflow": (0, K, V, CAPACITY, ValueError),
    "multi-token overflow": (0, *kv(3), 4, ValueError),
    "start far past capacity": (0, K, V, 100, ValueError),
    "K wrong head_dim": (0, K[..., :3], V, 4, ValueError),
    "V wrong head_dim": (0, K, V[..., :3], 4, ValueError),
    "broadcastable head_dim": (0, K[..., :1], V[..., :1], 4, ValueError),
    "wrong batch": (0, K[:1], V[:1], 4, ValueError),
    "wrong head count": (0, K[:, :1], V[:, :1], 4, ValueError),
    "not 4D": (0, K[0], V[0], 4, ValueError),
    "K and V lengths differ": (0, K, kv(2)[1], 4, ValueError),
    "wrong V dtype": (0, K, V.half(), 4, ValueError),
}


@pytest.mark.parametrize("layer,k,v,start,error", REJECTED.values(), ids=REJECTED.keys())
def test_rejected_update_leaves_every_layer_unchanged(cache, layer, k, v, start, error):
    before = snapshot(cache)
    with pytest.raises(error):
        cache.update(layer, k, v, start)
    assert all(torch.equal(a, b) for a, b in zip(before, snapshot(cache), strict=True))
    # The cache still works afterwards.
    k_all, _ = cache.update(0, K, V, 4)
    assert k_all.shape[2] == 5 and torch.equal(k_all[:, :, 4:], K)


@pytest.mark.parametrize("sizes", [[6], [1] * 6, [4, 2], [5, 1]], ids=str)
def test_writes_may_end_exactly_at_capacity(sizes):
    cache = StaticKVCache(1, BATCH, HEADS, CAPACITY, DIM, torch.float32, "cpu")
    k, v = kv(CAPACITY)
    start = 0
    for size in sizes:
        k_all, v_all = cache.update(0, k[:, :, start:start + size], v[:, :, start:start + size], start)
        start += size
        assert torch.equal(k_all, k[:, :, :start]) and torch.equal(v_all, v[:, :, :start])
    assert start == CAPACITY


def test_layers_are_independent(cache):
    before = snapshot(cache)
    cache.update(1, *kv(2, seed=9), 4)
    after = snapshot(cache)
    changed = [not torch.equal(a, b) for a, b in zip(before, after, strict=True)]
    assert changed == [False, True, False] * 2  # K layers, then V layers


FRESH_K, FRESH_V = kv(3, seed=7)
OVERLAPS = {  # each writes positions 1-3 of layer 0
    "V overlaps V cache": lambda k, v: (FRESH_K, v[:, :, 0:3]),
    "K overlaps K cache": lambda k, v: (k[:, :, 0:3], FRESH_V),
    "V is a view of K cache": lambda k, v: (FRESH_K, k[:, :, 0:3]),
    "K is a view of V cache": lambda k, v: (v[:, :, 0:3], FRESH_V),
    "K and V swapped in place": lambda k, v: (v[:, :, 1:4], k[:, :, 1:4]),
}


@pytest.mark.parametrize("make_inputs", OVERLAPS.values(), ids=OVERLAPS.keys())
def test_inputs_that_alias_the_cache_are_written_correctly(cache, make_inputs):
    before = snapshot(cache)
    pointers = [t.data_ptr() for t in cache.k_cache + cache.v_cache]
    k_new, v_new = make_inputs(cache.k_cache[0], cache.v_cache[0])
    expected = [t.clone() for t in before]
    expected[0][:, :, 1:4], expected[LAYERS][:, :, 1:4] = k_new.clone(), v_new.clone()
    cache.update(0, k_new, v_new, 1)
    assert all(torch.equal(a, b) for a, b in zip(expected, snapshot(cache), strict=True))
    assert [t.data_ptr() for t in cache.k_cache + cache.v_cache] == pointers  # still in place


def test_rejected_aliasing_update_changes_nothing(cache):
    before = snapshot(cache)
    with pytest.raises(ValueError, match="overflow"):
        cache.update(0, cache.v_cache[0][:, :, 0:3], cache.k_cache[0][:, :, 0:3], 4)
    assert all(torch.equal(a, b) for a, b in zip(before, snapshot(cache), strict=True))


def test_ordinary_updates_are_not_cloned(cache, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "clone", lambda *a, **k: pytest.fail("cloned an ordinary input"))
    cache.update(0, K, V, 4)
    cache.update(0, *(t[1][:, :, 0:1] for t in (cache.k_cache, cache.v_cache)), 5)  # another layer's storage is safe


@pytest.mark.parametrize("sizes", [[6], [1] * 6, [3, 1, 2]], ids=str)
def test_static_and_dynamic_caches_agree(sizes):
    static = StaticKVCache(LAYERS, BATCH, HEADS, CAPACITY, DIM, torch.float32, "cpu")
    dynamic = KVCache(LAYERS)
    start = 0
    for size in sizes:
        for layer in range(LAYERS):
            new = kv(size, seed=10 * start + layer)
            for a, b in zip(static.update(layer, *new, start), dynamic.update(layer, *new), strict=True):
                assert torch.equal(a, b)
        start += size
