import torch


class KVCache:
    """Holds per-layer K,V tensors and grows them as new tokens arrive.

    Supports both the toy (batch, seq, d_k) shape (single implicit head)
    and the real (batch, num_kv_heads, seq, d_k) shape used for MHA/GQA/MQA
    -- sequence is always the second-to-last axis in both conventions, so
    concatenating on dim=-2 works for either shape without the caller needing
    to say which one they're using. This used to hardcode dim=1, which only
    happened to be correct for the 3D case; the GQA/MQA experiments
    (mha_gqa_mqa.py) never actually went through this class as a result, so
    it was never proven against the shape it was conceptually supposed to
    also support.
    """

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.k_cache: list = [None] * num_layers
        self.v_cache: list = [None] * num_layers

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        """
        k_new, v_new: (batch, seq_len_new, d_k) OR (batch, num_kv_heads, seq_len_new, d_k).
        seq_len_new = prompt_len during prefill, or 1 during decode.
        Returns the FULL k, v so far for this layer (old + new).
        A rejected update leaves the cache unchanged.
        """
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range for {self.num_layers} layers")
        # Only the last dim may differ between K and V (d_k vs d_v).
        if k_new.dim() not in (3, 4) or k_new.shape[:-1] != v_new.shape[:-1]:
            raise ValueError(f"incompatible k_new {tuple(k_new.shape)} and v_new {tuple(v_new.shape)}")
        if (k_new.dtype, k_new.device) != (v_new.dtype, v_new.device):
            raise ValueError(f"k_new is {k_new.dtype} on {k_new.device}, v_new is {v_new.dtype} on {v_new.device}")

        k_old, v_old = self.k_cache[layer_idx], self.v_cache[layer_idx]
        if k_old is not None:
            for name, old, new in (("k_new", k_old, k_new), ("v_new", v_old, v_new)):
                if (old.shape[:-2], old.shape[-1]) != (new.shape[:-2], new.shape[-1]):
                    raise ValueError(f"{name} {tuple(new.shape)} does not extend cached {tuple(old.shape)}")
                if (old.dtype, old.device) != (new.dtype, new.device):
                    raise ValueError(f"{name} is {new.dtype} on {new.device}, cache is {old.dtype} on {old.device}")
            # Build both before storing either, in case the second allocation fails.
            k_new = torch.cat([k_old, k_new], dim=-2)
            v_new = torch.cat([v_old, v_new], dim=-2)
        self.k_cache[layer_idx], self.v_cache[layer_idx] = k_new, v_new
        return k_new, v_new

    def seq_len(self, layer_idx: int) -> int:
        if self.k_cache[layer_idx] is None:
            return 0
        return self.k_cache[layer_idx].shape[-2]


