# Historical results: do not quote

These four figures were made in September 2026 by [`plot.py`](../../plot.py), which has the measurements
typed into the script. They have no raw trial files, and they predate the correctness and memory fixes
in the benchmark code. The current results are in [`final_gpu_v1/`](../final_gpu_v1/summary.md).

- `decode_latency_vs_context.png`
- `ttft_vs_context.png`
- `peak_memory_vs_context.png`
- `throughput_vs_context.png`

Earlier versions of the main README also made claims that no longer stand:

| Earlier claim | Status |
|---|---|
| About 16% lower latency from GQA/MQA in the synthetic test | Withdrawn. It came from the order the configurations ran in. With rotated order, fewer KV heads were not faster |
| INT8 perplexity 8.3% worse (naive) and 4.35% worse (per token) | Replaced by 9.21% and 4.61%. The earlier code computed its scales in FP16 |
| Static caching gives more consistent update times | Partly stands. Static step time stays flat as the cache grows and dynamic step time rises at 4,096, but dynamic was still faster at every length |
