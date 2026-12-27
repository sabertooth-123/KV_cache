# Final GPU benchmarks (v1)

RTX 4060 Laptop (8 GB), Qwen2.5-0.5B-Instruct, FP16, greedy decoding, run on 2026-12-27 on top of
commit `42f4491` with uncommitted benchmark changes. Two discarded warm-ups, then 5 timed trials.
Full tables: `tables.md`. Raw trials: the CSV files. Checks: `validation.json`.

Two attention implementations were measured. *Native* is PyTorch SDPA as Transformers calls it for
this GQA model. *Expanded-KV* is this project's opt-in version, which repeats the KV heads first.

## Verified findings

- **Caching pays off for long prompts, not short ones.** Decode speedup is 0.94-1.15x at 128-256
  tokens. At 2,048 it is 15.9x (native) and 4.9x (expanded). At 4,096 it is 11.4x (expanded).
  Native reaches 48.4x +/- 8.4 at 4,096, but its uncached run reserved more memory than was free.
- **The baseline matters.** Native speedups are larger mainly because native uncached decoding is
  much slower (1,686 vs 259 ms/token at 4,096), not because cached decoding is faster.
- **The KV cache is small here.** At 8,192 tokens it is 96 MB, exactly the theoretical size, next to
  942 MB of weights and 2,374 MB of prefill logits.
- **The attention implementation sets the peak at long contexts.** At 8,192 tokens peak allocation is
  9,553 MB native and 3,443 MB expanded. Only the attention implementation differs.
- **The dynamic cache was faster than the static one** at every length: 3.1 s vs 5.8 s for 4,096
  updates. Its last 50 updates do slow down at 4,096 (1.02 ms vs about 0.6 ms at shorter lengths).
  This times cache updates only, including this project's Python checks, not model inference.
- **Synthetic attention: fewer KV heads save storage, not time.** Storage falls 16x from MHA to MQA.
  Prefill latency is unchanged, and MHA had the lowest mean single-token latency.
- **Batching:** expanded-KV reaches 1,149 tokens/s at batch 32, against 37 at batch 1.
- **INT8, one 30-token example:** one scale per token gives 1.882x smaller storage and +4.61%
  perplexity; one scale per tensor gives 1.998x and +9.21%. Each changes 2 of 30 argmax tokens.

## Limitations

- Native uncached at 4,096, native batch 32 and native 8,192 reserved more memory than was free.
  Windows does not raise an out-of-memory error there, so their timings are not normal GPU speed.
  They are circled in the figures. No configuration failed.
- 58 of 60 cached/uncached pairs gave identical tokens. The other two are one prompt under both
  attention implementations, where the top two logits are tied or 0.0078 apart (`token_mismatches.json`).
- The GPU reached 90 C and throttled at times, despite waiting for it to cool between configurations.
- Decode steps are CPU-limited, so results depend on the CPU. The run was pinned to performance cores.
  An earlier unpinned run is in `superseded/run1_unpinned`; its timings must not be used.
- The run was paused partway through the context benchmark and resumed 9 hours later with the same
  code. Native 8,192, INT8, dynamic/static and MHA/GQA/MQA come from the second part.
- Single-token MHA/GQA/MQA timings are under 0.3 ms and noisy; see the error bars.
- One GPU, one small model, random-token prompts. INT8 used one prompt, so it is an example only.

## Reproduce

```
python final_benchmarks.py --cpus 0 11   # needs the GPU; skips configurations already in the CSVs
python final_report.py                   # statistics, tables, figures and checks from the CSVs only
```

`--cpus 0 11` are the performance cores of an i7-13650HX. For a fresh run, move the CSVs away first.
