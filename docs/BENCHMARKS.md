# Benchmark details

This page defines what each benchmark measures. The results are in
[tables.md](../results/final_gpu_v1/tables.md), and a short interpretation is in
[summary.md](../results/final_gpu_v1/summary.md).

Only `results/final_gpu_v1/` is current. Older results are described in
[results/README.md](../results/README.md).

## Configurations

[`final_benchmarks.py`](../final_benchmarks.py) runs all six. The exact settings are saved in
[benchmark_config.json](../results/final_gpu_v1/benchmark_config.json).

| Benchmark | Type | Settings | Data |
|---|---|---|---|
| Cached and uncached decoding | Qwen | 128 to 4,096 tokens, batch 1, 16 new tokens | [cache_vs_no_cache.csv](../results/final_gpu_v1/cache_vs_no_cache.csv) |
| Batch size | Qwen | 512 tokens, batch 1 to 32, 16 new tokens, cached | [batch_scaling.csv](../results/final_gpu_v1/batch_scaling.csv) |
| Context length | Qwen | 128 to 8,192 tokens, batch 1, 8 new tokens, cached | [context_scaling.csv](../results/final_gpu_v1/context_scaling.csv) |
| INT8 cache | Qwen | One text prompt, 30 new tokens, native attention | [int8_quantization.csv](../results/final_gpu_v1/int8_quantization.csv) |
| Dynamic and static updates | Random tensors | 24 layers, 2 KV heads, dimension 64, 128 to 4,096 single-token updates | [dynamic_vs_static.csv](../results/final_gpu_v1/dynamic_vs_static.csv) |
| MHA, GQA and MQA | Random tensors | One layer, 16 query heads, 16/8/4/2/1 KV heads, 512 to 4,096 tokens | [mha_gqa_mqa.csv](../results/final_gpu_v1/mha_gqa_mqa.csv) |

The first three run with both native and expanded-KV attention.

## Procedure for the Qwen speed benchmarks

1. Wait up to 60 seconds for the GPU to cool to 72 °C.
2. Empty the allocator cache and run once. This gives the peak memory and is the first warm-up.
3. Run a second warm-up. It also reads the shapes of the logits and the cache tensors.
4. Run five timed trials, each with its own prompt.

Cached and uncached runs use the same five prompts, and their order alternates between trials. The order
of the two attention methods alternates between configurations.

The synthetic benchmarks also discard two warm-ups and time five trials. The dynamic/static order
alternates. The KV-head order rotates, so every count runs once in each position.

## Definitions

| Term | Meaning |
|---|---|
| Time to first token (`ttft_ms`) | Prefill plus choosing the first token |
| Decode latency (`decode_ms`) | Average time per step after the first token, including choosing the token |
| Uncached decoding | Every step runs the whole sequence and computes logits at every position, then uses only the last |
| Speedup | Uncached divided by cached decode latency for the same prompt, then averaged over five trials |
| Aggregate throughput | Batch size divided by mean decode latency. Prefill is excluded |
| Peak allocated | Most memory held by PyTorch tensors at once |
| Peak reserved | Most memory PyTorch took from the GPU, including unused blocks |
| `exceeds_vram` | Peak reserved was larger than the memory free at the start |
| `kv_theory_mb`, `kv_actual_mb` | Cache size from the formula, and the bytes in the real cache tensors after prefill |
| Update total (`total_ms`) | Sum of all update steps. Static preallocation is timed separately and not included |
| `early_ms`, `late_ms` | Average of the first 50 and last 50 update steps |
| Peak temporary | Extra memory used during a synthetic attention call, beyond its inputs |

All MB values are MiB. Standard deviations are sample standard deviations over five trials.

Because each speedup is an average of ratios, it can differ slightly from the ratio of the two average
latencies.

## Things to know before using the numbers

- **Uncached baseline.** Its forward passes compute vocabulary logits at every position, although only the
  last is needed. An optimized version could skip this, for example with `logits_to_keep=1` in Transformers.
  A cached decode step has only one position, so it has no such extra work. The recorded speedups are
  measured against the baseline as implemented. The speedup against an optimized one was not measured.
- **Attention kernels.** On CUDA, PyTorch 2.6 supports GQA in Flash Attention and in the math backend. The
  Windows build used here does not include Flash Attention:
  `torch.backends.cuda.is_flash_attention_available()` returns `False`. The native results may not carry
  over to builds that have it. No profiler was used to record which kernel ran.
- **Memory pressure.** Three native-attention configurations have `exceeds_vram` set: uncached at 4,096
  tokens, batch 32, and 8,192 tokens. They finished without an error, and Windows appears to have used
  system memory. Their memory values are what PyTorch reported, but their timings are not normal GPU speeds.
- **CPU cores.** A cached decode step took about 20 ms on this CPU's performance cores and 46 ms on its
  efficiency cores, so the run was pinned to the performance cores. This shows that core selection affects
  decode latency. The recorded summary and `final_benchmarks.py` call decoding CPU-limited, but no profiling
  was done, so the exact hardware bottleneck is not established.
- **Heat.** The GPU reached 90 °C. In [gpu_telemetry.csv](../results/final_gpu_v1/gpu_telemetry.csv), 120
  of 673 samples report thermal slowdown.
- **Two parts.** The run was paused during the context benchmark and continued about nine hours later with the
  same benchmark code. The native 8,192-token result, INT8 and both synthetic benchmarks come from the second part.
- **Token mismatches.** The two mismatches, with their top-two scores, are in
  [token_mismatches.json](../results/final_gpu_v1/token_mismatches.json).
- **INT8.** The naive version uses one scale per tensor and also converts the whole cache again after each
  token. The per-token version changes both, so the comparison does not separate the two effects.

## Individual scripts

The final results use `final_benchmarks.py` and `final_report.py`. The scripts below are the smaller
experiments that came first. They print to the terminal and don't change the final results. All except
`plot.py` need an NVIDIA GPU.

| Script | Purpose |
|---|---|
| [`cache_vs_no_cache.py`](../cache_vs_no_cache.py) | Cached and uncached decoding. The final run uses its timing loops |
| [`batch_scaling.py`](../batch_scaling.py) | Batch size |
| [`context_scaling.py`](../context_scaling.py) | Context length |
| [`static_cache_experiment.py`](../static_cache_experiment.py) | Static cache, and its comparison with the dynamic cache |
| [`mha_gqa_mqa.py`](../mha_gqa_mqa.py) | Synthetic attention with different numbers of KV heads |
| [`cache_precision.py`](../cache_precision.py) | Storage and speed of FP16 and INT8 tensors |
| [`precision_perplexity.py`](../precision_perplexity.py) | INT8 cache and perplexity. The final run uses its functions |
| [`verify_memory.py`](../verify_memory.py) | Compares the memory formula with real GPU allocation |
| [`inspect_cache.py`](../inspect_cache.py) | Shows the cache object used by Transformers |
| [`mech_interp_kv.py`](../mech_interp_kv.py) | Side experiment: sets one cached position to zero and compares the output. One prompt, no saved results |
| [`diagnose_4096.py`](../diagnose_4096.py) | Diagnostic for unstable uncached timings at 4,096 tokens |
| [`plot.py`](../plot.py) | Draws the historical figures. Not used for current results |
