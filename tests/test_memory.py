from memory import ModelConfig, kv_cache_bytes


def test_qwen_cache_at_8192_tokens_is_96_mib():
    # Worked out by hand: 2 * 24 * 1 * 8192 * 2 * 64 * 2 bytes.
    config = ModelConfig(num_layers=24, num_kv_heads=2, head_dim=64)
    assert kv_cache_bytes(config, batch_size=1, seq_len=8192, dtype="fp16") == 100_663_296  # 96 MiB
