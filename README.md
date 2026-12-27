# KV Cache from Scratch: Attention, Memory and LLM Inference

I implemented attention and KV caching from scratch in PyTorch, then measured what caching does to
speed and memory on a real model, Qwen2.5-0.5B-Instruct, on a laptop GPU with 8 GB of memory.

**Blog post:** [What I learned building a KV cache from scratch](https://evergreen-learning-5e5.notion.site/What-I-learned-building-a-KV-cache-from-scratch-3e2cb2d4f8b480729e12f7518c03854f?pvs=74)

## Project overview

A language model generates one token at a time. For each new token, attention needs the keys (K) and
values (V) of every earlier token. Without a cache, the model processes the whole sequence again at
every step. A KV cache stores K and V, so each step only processes the newest token.

- **Written from scratch:** the attention functions, the dynamic and static caches, the INT8 cache
  format and the memory calculator.
- **Evaluated with Hugging Face Transformers:** decoding speed, batch size, context length and INT8
  quality, using Qwen2.5-0.5B-Instruct and the cache built into Transformers.

This is an implementation and measurement project. The techniques are well known, and I don't claim a
new algorithm.

## Key results

| What I measured | Result |
|---|---|
| Cached decoding, native attention, 2,048-token prompt | 453.08 → 28.61 ms/token, **15.90x** faster |
| Cached decoding, expanded-KV attention, 4,096-token prompt | 258.56 → 22.76 ms/token, **11.42x** faster |
| Decode throughput, expanded-KV, batch size 32 | about 1,149 tokens/s in total |
| KV cache size at 8,192 tokens | 96 MiB, equal to the formula |
| Peak GPU memory at 8,192 tokens, expanded-KV | about 3,443 MiB |
| 4,096 cache updates, no model | dynamic 3.08 s, static 5.84 s |
| MHA to MQA, synthetic tensors | 16x less KV storage, no faster |
| INT8 cache, one scale per token | 1.882x smaller, including FP32 scales |
| Cached and uncached tokens identical | 58 of 60 paired trials |

Speedups are the mean of five paired ratios, measured against my own uncached baseline, which does some
avoidable work (see [Limitations](#limitations)). "Native" and "expanded-KV" are two ways of running the
same attention, explained under [Implementation](#implementation).

**The largest speedup is not the fastest setup.** At 2,048 tokens native attention shows the larger
speedup (15.90x against 4.92x), but its cached decoding is slower: 28.61 ms/token against 24.93. Its
ratio is larger because its uncached baseline is much slower.

Native attention also reached 48.42x at 4,096 tokens. I don't use that as a headline, because the
uncached run reserved more memory than the GPU had free.

## Implementation

| Component | Where | What it does |
|---|---|---|
| Scaled dot-product attention | [`attention.py`](attention.py) | Single-head attention with an optional causal mask |
| MHA, GQA and MQA | [`attention.py`](attention.py) | One function; the number of KV heads decides which one it is |
| Offset-aware causal mask | [`attention.py`](attention.py) | Treats the queries as the last positions of the keys, so cached chunks are masked correctly |
| Dynamic cache | [`kv_cache.py`](kv_cache.py) | Grows with `torch.cat`; a rejected update changes nothing |
| Static cache | [`static_cache_experiment.py`](static_cache_experiment.py) | Allocates its full size first, then writes in place; rejects overflow |
| Prefill and decoding loops | [`test_kv_cache.py`](test_kv_cache.py), [`cache_vs_no_cache.py`](cache_vs_no_cache.py) | Greedy generation with and without a cache |
| INT8 quantization | [`quantization.py`](quantization.py) | One scale per tensor, or one per head and token |
| Expanded-KV attention | [`expand_kv.py`](expand_kv.py) | Opt-in attention for Transformers models |
| Memory formula | [`memory.py`](memory.py) | Predicts KV cache size |

**Native or expanded-KV.** Qwen2.5-0.5B uses GQA: 14 query heads share 2 KV heads. On CUDA,
PyTorch 2.6 supports GQA directly in Flash Attention and in its math backend. The Windows build I used
does not include Flash Attention, which leaves the math backend for native GQA, and that builds the full
attention matrix. Expanded-KV repeats the KV heads first, so kernels that need equal head counts can be
used too. The stored cache stays at 2 heads. Each model selects its attention explicitly, and nothing is
patched globally.

This comes from PyTorch's documentation and a check of my build. I did not profile which kernel ran. A
build with Flash Attention may give different native results.

```mermaid
flowchart LR
    P["Prompt tokens"] --> F["Prefill: process all positions"]
    F -->|"store K, V"| C[("KV cache")]
    F --> T["Next token"]
    T --> D["Decode: process one token"]
    C -->|"earlier K, V"| D
    D -->|"append new K, V"| C
    D -->|"repeat"| T
```

## KV cache memory

$$M = 2 \times L \times B \times S \times H_{KV} \times D \times b$$

| Symbol | Meaning | Example |
|---|---|---|
| $2$ | Keys and values | 2 |
| $L$ | Layers | 24 |
| $B$ | Batch size | 1 |
| $S$ | Sequence length | 8,192 |
| $H_{KV}$ | KV heads | 2 |
| $D$ | Dimension of each head | 64 |
| $b$ | Bytes per element | 2 (FP16) |

For Qwen2.5-0.5B-Instruct this gives 2 × 24 × 1 × 8,192 × 2 × 64 × 2 = 100,663,296 bytes = **96 MiB**.
The measured cache tensors matched the formula at every length.

**Peak memory is much larger than the cache.** In the expanded-KV run at 8,192 tokens, the peak was
3,443 MiB. The weights took 942 MiB, the prefill logits 2,374 MiB and the cache 96 MiB. The logits are
that large because my benchmark keeps a score for all 151,936 vocabulary entries at every prompt
position. Generation only needs the last position.

## Benchmark methodology

| Setting | Value |
|---|---|
| GPU | RTX 4060 Laptop, 8 GB |
| Model | Qwen/Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| Software | Python 3.12.3, PyTorch 2.6.0+cu124, CUDA 12.4, Transformers 5.17.0, Windows 11 |
| Decoding | FP16, greedy |
| Prompts | Random token IDs with fixed seeds |
| Trials | 2 discarded warm-ups, then 5 timed trials per configuration |
| CPU | Pinned to logical CPUs 0–11, the performance cores of an i7-13650HX |

- **Timing:** I call `torch.cuda.synchronize()` before starting and stopping each timer. Decode latency
  is the average time per token after the first, so prefill is excluded.
- **Uncached baseline:** each step runs the whole sequence and computes vocabulary logits at every
  position, although only the last one is needed.
- **Pairing:** cached and uncached runs use the same prompt, and their order alternates between trials.
- **Memory:** peak allocated memory comes from a separate pass that starts with an empty allocator cache.
- **Units:** MB in the figures and CSV files means MiB (1,024² bytes).

INT8 is a single evaluation with no timing. The MHA/GQA/MQA and cache-update tests use random tensors
and no model, so they say nothing direct about Qwen's speed. Definitions for every benchmark are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Experimental results

Error bars show one standard deviation. A black ring marks a configuration that reserved more memory
than the GPU had free. Every figure is drawn from the CSV files in
[`results/final_gpu_v1/`](results/final_gpu_v1/), and all values are in
[tables.md](results/final_gpu_v1/tables.md).

### 1. Decode latency

![Decode latency with and without a KV cache](results/final_gpu_v1/figures/1_decode_latency.png)

This is the time per generated token after prefill. Without a cache it rises steeply with prompt length,
because every step processes the whole sequence. With a cache it stays between 21.5 and 35.7 ms.
([SVG](results/final_gpu_v1/figures/1_decode_latency.svg))

### 2. Decode speedup

![Decode speedup from caching](results/final_gpu_v1/figures/2_decode_speedup.png)

This is uncached time divided by cached time. Below 512 tokens caching gives little or no benefit
(0.94x to 1.15x). The benefit then grows with prompt length. The ringed native point at 4,096 tokens is
not representative. ([SVG](results/final_gpu_v1/figures/2_decode_speedup.svg))

### 3. Dynamic and static cache updates

![Dynamic and static cache update time](results/final_gpu_v1/figures/3_dynamic_vs_static.png)

This times cache updates only, with no model. My dynamic cache was faster at every length, although its
last 50 updates slowed from 0.60 ms at 2,048 tokens to 1.02 ms at 4,096. The static time includes my
Python checks on every write, so this compares two implementations, not two ideas.
([SVG](results/final_gpu_v1/figures/3_dynamic_vs_static.svg))

<details>
<summary><b>4 and 5. Synthetic MHA, GQA and MQA</b> (random tensors, not Qwen)</summary>

### 4. Storage

![Synthetic KV storage by number of KV heads](results/final_gpu_v1/figures/4_synthetic_mha_gqa_mqa_memory.png)

One attention layer with 16 query heads. Going from 16 KV heads to 1 cuts stored K and V by 16x, exactly
as the formula predicts. Temporary memory during prefill barely changes, because my implementation still
builds the full attention matrix for every query head.
([SVG](results/final_gpu_v1/figures/4_synthetic_mha_gqa_mqa_memory.svg))

### 5. Latency

![Synthetic attention latency by number of KV heads](results/final_gpu_v1/figures/5_synthetic_mha_gqa_mqa_latency.png)

Prefill time is almost the same for every KV-head count. For a single token, MHA had the lowest average
time, but these timings are below 0.3 ms and noisy. In this implementation, fewer KV heads saved storage
and not time. ([SVG](results/final_gpu_v1/figures/5_synthetic_mha_gqa_mqa_latency.svg))

</details>

### 6. Batch size and throughput

![Decode throughput by batch size](results/final_gpu_v1/figures/6_batch_throughput.png)

This is total generated tokens per second for 512-token prompts, with prefill excluded. Expanded-KV goes
from 37 tokens/s at batch 1 to about 1,149 at batch 32. The native result at batch 32 is ringed, so its
flattening there may come from memory pressure.
([SVG](results/final_gpu_v1/figures/6_batch_throughput.svg))

### 7. Context length and GPU memory

![Peak GPU memory by context length](results/final_gpu_v1/figures/7_context_memory.png)

The KV cache is a small part of peak memory at every length. At 8,192 tokens native attention peaked at
9,553 MiB and expanded-KV at 3,443 MiB, and the attention method was the only difference. The native run
did not fit: it finished, but its prefill took 46.3 seconds against 0.57.
([SVG](results/final_gpu_v1/figures/7_context_memory.svg))

### 8. INT8 storage and perplexity

![INT8 cache size and perplexity](results/final_gpu_v1/figures/8_int8_storage_perplexity.png)

This compares the size of the stored cache and the perplexity on one 30-token continuation. Both INT8
versions are close to half the FP16 size, and both raise perplexity. One example is too little to judge
general quality. ([SVG](results/final_gpu_v1/figures/8_int8_storage_perplexity.svg))

## INT8 quantization

| Cache format | Perplexity | Increase | Size reduction |
|---|---|---|---|
| FP16 reference | 1.9691 | | |
| Naive INT8, one scale per tensor | 2.1505 | 9.21% | 1.998x |
| INT8, one scale per head and token | 2.0599 | 4.61% | 1.882x |

- **Scale:** the largest absolute value divided by 127, computed and stored in FP32. In FP16 this
  division can underflow to zero for very small values.
- **Quantize once:** the naive version converts the whole cache again after every token. The per-token
  version converts each token once and never changes it. The two versions differ in both ways, so I can't
  say how much each change helped.
- **Why 1.882x and not 2x:** a 64-value head takes 128 bytes in FP16. In INT8 it takes 64 bytes plus a
  4-byte scale, and 128 / 68 = 1.882.
- **Size is not peak memory:** this is the size of the compressed data. My evaluation also keeps an FP16
  copy for the model to use, so it does not reduce peak GPU memory.

**This experiment used one prompt and one 30-token continuation.** It is an example, not a quality
benchmark.

## Correctness and testing

**518 automated tests pass on the CPU.** They need no GPU and no model download. They cover:

- **Attention:** compared with PyTorch's own attention in FP64, for MHA, GQA and MQA with several head
  counts, batch sizes 1 and 3, and FP32, FP16 and BF16.
- **Caching:** cached results match full recomputation, for prefill, single tokens and uneven chunks.
- **Cache updates:** overflow, wrong shapes and simulated allocation failures leave the cache unchanged.
- **INT8:** all-zero, very small and very large values, and the largest value mapping to ±127.
- **Memory formula:** the 96 MiB example above, checked against a fixed number.
- **Transformers integration:** small, randomly initialized Qwen2 models.
- **Imports:** importing a module never starts work or changes PyTorch.

**On the GPU, 58 of 60 cached and uncached generations matched exactly.** Both mismatches came from the
same 1,024-token prompt, once with each attention method. The top two scores were either tied or 0.0078125
apart, so a small FP16 rounding difference was enough to change the choice. I don't claim that cached and
uncached decoding always give the same tokens.

## Limitations

- I tested one laptop GPU and one small model, with random-token prompts.
- My uncached baseline computes logits it does not need. An optimized version would compute only the last
  position. The speedups are real measurements against my baseline, but I have not measured the speedup
  against an optimized one, and it would probably be smaller.
- The native-attention results come from a PyTorch build without Flash Attention.
- The GPU reached 90 °C and slowed down during parts of the run, although I let it cool between
  configurations.
- Three native-attention configurations needed more memory than was free: uncached at 4,096 tokens,
  batch 32, and 8,192 tokens. Windows did not report an out-of-memory error, so their timings are not
  normal GPU speeds.
- INT8 quality comes from one short example.
- The synthetic attention results don't show end-to-end speedups.
- The static cache timings include Python overhead from my implementation.
- The type of CPU core changed the measured decode latency, which is why I pinned the run. I did not
  profile the hardware, so I have not established the exact bottleneck.

## Reproducibility

Use Python 3.12, the version I tested. The pinned PyTorch and NumPy also have Python 3.13 packages, but I
haven't tested them. Python 3.14 won't work, because PyTorch 2.6.0 has no package for it. The tests and figures don't need a GPU.

```bash
git clone https://github.com/sabertooth-123/KV_cache.git
cd KV_cache
python -m venv venv
venv\Scripts\activate            # Linux or macOS: source venv/bin/activate

# NVIDIA GPU. Without one, replace cu124 with cpu
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

```bash
python -m pytest                 # all 518 tests
python test_kv_cache.py          # the original correctness tests only
python final_report.py           # statistics, tables and figures from the saved CSV files
```

`final_report.py` overwrites the generated files in `results/final_gpu_v1/`, but never the measurements.
To put the recorded versions back, run `git checkout -- results/final_gpu_v1`.

To run the benchmarks yourself, you need an NVIDIA GPU and the model. Move the recorded results away
first, because finished configurations are skipped.

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct
mv results/final_gpu_v1 results/recorded_v1
python final_benchmarks.py
python final_report.py
```

I used `--cpus 0 11` to pin the run to my performance cores. **Those numbers are specific to my CPU.** On
another machine, leave the option out or choose your own cores. More detail is in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository structure

```text
KV_cache/
├── attention.py, kv_cache.py, static_cache_experiment.py    core: attention and caches
├── quantization.py, expand_kv.py, memory.py                 core: INT8, expanded-KV, memory formula
├── final_benchmarks.py                                      runs the final GPU benchmarks
├── final_report.py                                          builds tables and figures from the CSVs
├── test_kv_cache.py                                         original correctness tests
├── tests/                                                   automated test suite
├── docs/                                                    benchmark and reproduction details
├── results/
│   ├── final_gpu_v1/                                        current results
│   └── historical/                                          early figures, not current
└── other *.py files                                         individual experiments and diagnostics
```

The individual experiment scripts are listed in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#individual-scripts).

## What I learned

- **Caching matters most for long prompts.** It removes repeated work, and a short prompt has little
  repeated work to remove.
- **Less KV storage does not mean the same gain in speed.** In my synthetic test, 16x less storage gave
  no speedup, because the attention scores are still computed for every query head.
- **Static allocation is not automatically faster.** It avoids copying old tokens, but my
  version was still slower at every length I tested.
- **The cache is only part of peak memory.** Here the weights, the logits and the attention method
  mattered more.
- **FP16 can change greedy decoding.** When two tokens are nearly tied, a rounding difference can pick
  the other one.
- **Benchmark method can change the conclusion.** In my first full run, Windows moved the process between
  fast and slow CPU cores, and cached decoding looked about twice as slow in many configurations. I kept
  that run, marked it as superseded, and measured everything again with fixed cores.
