"""Final GPU benchmark run: one raw CSV row per trial in results/final_gpu_v1/.

Rows are written once a configuration is complete and finished configurations are skipped,
so an interrupted run can simply be restarted. Figures and statistics: final_report.py.

Each model configuration runs: one isolated memory pass after empty_cache() (also the first
discarded warm-up), a second warm-up, then TRIALS timed trials with a warm allocator.
Conditions being compared share the same prompts and alternate their order between trials.

One decode step is limited by the CPU, so on a hybrid CPU the core type decides the result: here
about 20 ms/token on performance cores and 46 on efficiency cores. The run is therefore pinned to
the performance cores (--cpus), and waits for the GPU to cool down before each configuration.
"""
import argparse
import csv
import ctypes
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use the local model only

import torch

import cache_vs_no_cache
import precision_perplexity
import static_cache_experiment as cache_experiment
from attention import scaled_dot_product_attention_gqa
from expand_kv import EXPANDED_KV, NATIVE
from kv_cache import KVCache

DEVICE = "cuda"
OUT = Path("results/final_gpu_v1")
TRIALS = 5
MB = 1024**2
CONFIG = {
    "trials": TRIALS,
    "discarded_warmups": 2,
    "dtype": "float16",
    "decoding": "greedy",
    "prompts": "random token ids from a CPU generator, seed = 1000 * context_length + 10 * batch + trial",
    "attention": [NATIVE, EXPANDED_KV],
    "cache_vs_no_cache": {"context_lengths": [128, 256, 512, 1024, 2048, 4096], "batch": 1, "new_tokens": 16},
    "dynamic_vs_static": {"lengths": [128, 256, 512, 1024, 2048, 4096], "layers": 24, "kv_heads": 2, "head_dim": 64,
                          "early_late_window": 50, "seed": 0},
    "mha_gqa_mqa": {"context_lengths": [512, 1024, 2048, 4096], "query_heads": 16, "kv_heads": [16, 8, 4, 2, 1],
                    "head_dim": 64, "calls_per_trial": {"prefill": 3, "single_token": 50}, "seed": 0},
    "batch_scaling": {"context_length": 512, "batches": [1, 2, 4, 8, 16, 32], "new_tokens": 16},
    "context_scaling": {"context_lengths": [128, 256, 512, 1024, 2048, 4096, 6144, 8192], "batch": 1, "new_tokens": 8},
    "int8_quantization": {"prompt": precision_perplexity.PROMPT, "new_tokens": 30, "attention": NATIVE},
}
MODEL_FIELDS = [
    "attention", "context", "batch", "mode", "kind", "trial", "order", "status", "ttft_ms", "decode_ms", "decode_ms_steps",
    "peak_allocated_mb", "peak_reserved_mb", "vram_available_mb", "exceeds_vram", "weights_mb", "kv_theory_mb",
    "kv_actual_mb", "logits_shape", "logits_mb", "tokens", "error",
]
CACHE_FIELDS = [
    "cache", "length", "trial", "order", "status", "early_ms", "late_ms", "median_ms", "mean_ms", "total_ms",
    "preallocation_ms", "final_allocated_mb", "peak_allocated_mb", "contents_equal", "error",
]
HEAD_FIELDS = [
    "phase", "context", "kv_heads", "trial", "order", "status", "latency_ms", "kv_theory_mb", "kv_actual_mb",
    "peak_temporary_mb", "error",
]
INT8_FIELDS = [
    "method", "perplexity", "relative_difference_pct", "argmax_disagreements", "steps", "stored_bytes",
    "fp16_equivalent_bytes", "reduction",
]


class Table:
    def __init__(self, name, fields):
        self.path, self.fields = OUT / f"{name}.csv", fields

    def rows(self):
        if not self.path.exists():
            return []
        with open(self.path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def done(self, **config):
        return any(all(row[k] == str(v) for k, v in config.items()) for row in self.rows())

    def append(self, rows):
        new = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, self.fields)
            if new:
                writer.writeheader()
            writer.writerows(rows)


def pin_to_cpus(first, last):
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        mask = sum(1 << cpu for cpu in range(first, last + 1))
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask):
            raise OSError("could not set the CPU affinity")
    else:
        os.sched_setaffinity(0, range(first, last + 1))
    CONFIG["pinned_logical_cpus"] = [first, last]


def cool_down(target=72, max_seconds=60):
    end = time.monotonic() + max_seconds
    while time.monotonic() < end:
        reading = command_output("nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader")
        if not reading.isdigit() or int(reading) <= target:
            break
        time.sleep(2)


def release_memory():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def catch_oom(fn, *args):
    """(result, None), or (None, message) for a genuine CUDA OOM. Other errors propagate."""
    try:
        return fn(*args), None
    except RuntimeError as e:  # includes torch.cuda.OutOfMemoryError; the driver can also raise a plain one
        if "out of memory" not in str(e).lower():
            raise
        message = str(e).splitlines()[0]
    release_memory()  # outside the except block, so the traceback no longer holds tensors
    return None, message


def start_peak():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000


# --- Qwen benchmarks (A, D, E) ---
DECODE = {"cached": cache_vs_no_cache.run_with_cache, "uncached": cache_vs_no_cache.run_no_cache}


def make_prompt(vocab_size, batch, context, trial):
    g = torch.Generator().manual_seed(1000 * context + 10 * batch + trial)
    return torch.randint(0, vocab_size, (batch, context), generator=g).to(DEVICE)


def kv_bytes(past):
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in past.layers)


def measure_decoding(model, base, modes, new_tokens):
    config = model.config
    prompts = [make_prompt(config.vocab_size, base["batch"], base["context"], t) for t in range(TRIALS)]
    head_dim = config.hidden_size // config.num_attention_heads
    theory = (2 * config.num_hidden_layers * base["batch"] * base["context"] * config.num_key_value_heads * head_dim * 2) / MB
    weights = sum(p.nbytes for p in model.parameters()) / MB
    rows = []
    for mode in modes:  # isolated memory pass, also the first warm-up
        release_memory()
        available = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()) / MB
        start_peak()
        DECODE[mode](model, prompts[0], new_tokens)
        reserved = torch.cuda.max_memory_reserved() / MB
        rows.append({
            **base, "mode": mode, "kind": "memory", "status": "ok", "peak_reserved_mb": reserved, "weights_mb": weights,
            "peak_allocated_mb": torch.cuda.max_memory_allocated() / MB, "vram_available_mb": available,
            "exceeds_vram": reserved > available,
        })
    for mode, row in zip(modes, rows):  # second warm-up; also reads the prefill output's shapes
        prefill = {}

        def read_shapes(module, args, output):
            if not prefill:
                prefill.update(logits_shape=str(tuple(output.logits.shape)), logits_mb=output.logits.nbytes / MB)
                if output.past_key_values is not None:
                    prefill.update(kv_actual_mb=kv_bytes(output.past_key_values) / MB, kv_theory_mb=theory)

        hook = model.register_forward_hook(read_shapes)
        DECODE[mode](model, prompts[0], new_tokens)
        hook.remove()
        row.update(prefill)
    for trial, prompt in enumerate(prompts):
        for order, mode in enumerate(modes if trial % 2 == 0 else modes[::-1]):
            start_peak()
            ttft, decode, tokens = DECODE[mode](model, prompt, new_tokens)
            rows.append({
                **base, "mode": mode, "kind": "trial", "trial": trial, "order": order, "status": "ok",
                "ttft_ms": ttft * 1000, "decode_ms": sum(decode) / len(decode) * 1000,
                "decode_ms_steps": " ".join(f"{t * 1000:.4f}" for t in decode),
                "peak_allocated_mb": torch.cuda.max_memory_allocated() / MB,
                "tokens": "|".join(" ".join(map(str, seq)) for seq in tokens.tolist()),
            })
    return rows


def sweep_model(name, model, configs, modes, new_tokens):
    table, stopped = Table(name, MODEL_FIELDS), set()
    for i, (context, batch) in enumerate(configs):
        for attention in CONFIG["attention"] if i % 2 == 0 else CONFIG["attention"][::-1]:
            base = {"attention": attention, "context": context, "batch": batch}
            if attention in stopped or table.done(**base):
                continue
            cool_down()
            model.set_attn_implementation(attention)
            assert model.config._attn_implementation == attention and not model.training
            rows, error = catch_oom(measure_decoding, model, base, modes, new_tokens)
            if error:
                rows = [{**base, "mode": "+".join(modes), "kind": "failed", "status": "oom", "error": error}]
                stopped.add(attention)
            elif any(row.get("exceeds_vram") for row in rows):
                print(f"   {base}: more memory than free VRAM, larger sizes skipped")
                stopped.add(attention)
            table.append(rows)
            release_memory()
            print(f"   {name} {base} {'OOM' if error else 'ok'}", flush=True)


def find_mismatches(model):
    """Explain any cached/uncached token difference: first step and both top-2 logit margins."""
    rows = [r for r in Table("cache_vs_no_cache", MODEL_FIELDS).rows() if r["kind"] == "trial"]
    pairs = {}
    for r in rows:
        pairs.setdefault((r["attention"], int(r["context"]), int(r["trial"])), {})[r["mode"]] = r["tokens"].split()
    found = []
    for (attention, context, trial), tokens in pairs.items():
        step = next((i for i, (a, b) in enumerate(zip(tokens["cached"], tokens["uncached"], strict=True)) if a != b), None)
        if step is None:
            continue
        model.set_attn_implementation(attention)
        prompt = make_prompt(model.config.vocab_size, 1, context, trial)
        shared = torch.tensor([[int(t) for t in tokens["uncached"][:step]]], dtype=torch.long, device=DEVICE)
        detail = {"attention": attention, "context": context, "trial": trial, "first_mismatch_step": step}
        with torch.inference_mode():
            full = model(torch.cat([prompt, shared], dim=1), use_cache=False, logits_to_keep=1).logits[0, -1]
            out = model(prompt, use_cache=True, logits_to_keep=1)
            for t in range(step):
                out = model(shared[:, t:t + 1], past_key_values=out.past_key_values, use_cache=True)
        for mode, logits in (("uncached", full), ("cached", out.logits[0, -1])):
            top = logits.float().topk(2)
            detail[mode] = {"top2_tokens": top.indices.tolist(), "margin": (top.values[0] - top.values[1]).item()}
        found.append(detail)
        del full, out
    (OUT / "token_mismatches.json").write_text(json.dumps({"pairs_compared": len(pairs), "mismatches": found}, indent=2))
    print(f"   {len(found)} of {len(pairs)} cached/uncached pairs differ")


# --- B: cache updates only, no model ---
def run_cache_updates(kind, k, v):
    c, length = CONFIG["dynamic_vs_static"], k.shape[2]
    layers = c["layers"]
    steps = [(k[:, :, i:i + 1], v[:, :, i:i + 1]) for i in range(length)]
    release_memory()
    before = torch.cuda.memory_allocated()
    start_peak()
    made = []
    if kind == "static":
        shape = (layers, 1, c["kv_heads"], length, c["head_dim"], torch.float16, DEVICE)
        preallocation_ms = timed(lambda: made.append(cache_experiment.StaticKVCache(*shape)))
    else:
        made.append(KVCache(layers))
        preallocation_ms = 0.0
    cache, times = made[0], []
    for pos, (k_new, v_new) in enumerate(steps):
        position = (pos,) if kind == "static" else ()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for layer in range(layers):
            cache.update(layer, k_new, v_new, *position)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    window, ordered = c["early_late_window"], sorted(times)
    return {
        "early_ms": sum(times[:window]) / window, "late_ms": sum(times[-window:]) / window,
        "median_ms": (ordered[(length - 1) // 2] + ordered[length // 2]) / 2, "mean_ms": sum(times) / length,
        "total_ms": sum(times), "preallocation_ms": preallocation_ms,
        "final_allocated_mb": (torch.cuda.memory_allocated() - before) / MB,
        "peak_allocated_mb": (torch.cuda.max_memory_allocated() - before) / MB,
        "contents_equal": all(torch.equal(a, k) and torch.equal(b, v) for a, b in zip(cache.k_cache, cache.v_cache)),
    }


def benchmark_cache_updates():
    c, table = CONFIG["dynamic_vs_static"], Table("dynamic_vs_static", CACHE_FIELDS)
    for length in c["lengths"]:
        if table.done(length=length):
            continue
        g = torch.Generator().manual_seed(c["seed"] + length)
        k, v = (torch.randn(1, c["kv_heads"], length, c["head_dim"], generator=g).half().to(DEVICE) for _ in range(2))
        kinds, rows = ["dynamic", "static"], []
        cool_down()
        for _ in range(2):  # discarded
            for kind in kinds:
                run_cache_updates(kind, k, v)
        for trial in range(TRIALS):
            for order, kind in enumerate(kinds if trial % 2 == 0 else kinds[::-1]):
                rows.append({"cache": kind, "length": length, "trial": trial, "order": order, "status": "ok",
                             **run_cache_updates(kind, k, v)})
        table.append(rows)
        print(f"   dynamic_vs_static length={length} ok", flush=True)


# --- C: synthetic attention on random tensors ---
def measure_heads(phase, context):
    c = CONFIG["mha_gqa_mqa"]
    heads, dim = c["query_heads"], c["head_dim"]
    g = torch.Generator().manual_seed(c["seed"] + context)
    q, k, v = (torch.randn(1, heads, context, dim, generator=g).half().to(DEVICE) for _ in range(3))
    q = q if phase == "prefill" else q[:, :, -1:].clone()
    stored = {h: (k[:, :h].clone(), v[:, :h].clone()) for h in c["kv_heads"]}
    calls = c["calls_per_trial"][phase]

    def attend(h):
        for _ in range(calls):
            scaled_dot_product_attention_gqa(q, *stored[h], heads, h, causal=True)

    rows = []
    with torch.inference_mode():
        for _ in range(2):  # discarded
            for h in c["kv_heads"]:
                attend(h)
        for trial in range(TRIALS):
            shift = trial % len(c["kv_heads"])  # every KV-head count gets every position once
            for order, h in enumerate(c["kv_heads"][shift:] + c["kv_heads"][:shift]):
                start_peak()
                before = torch.cuda.memory_allocated()
                latency = timed(lambda: attend(h)) / calls
                rows.append({
                    "phase": phase, "context": context, "kv_heads": h, "trial": trial, "order": order, "status": "ok",
                    "latency_ms": latency, "kv_theory_mb": 2 * h * context * dim * 2 / MB,
                    "kv_actual_mb": sum(t.nbytes for t in stored[h]) / MB,
                    "peak_temporary_mb": (torch.cuda.max_memory_allocated() - before) / MB,
                })
    return rows


def benchmark_heads():
    table = Table("mha_gqa_mqa", HEAD_FIELDS)
    for phase in ("prefill", "single_token"):
        for context in CONFIG["mha_gqa_mqa"]["context_lengths"]:
            if table.done(phase=phase, context=context):
                continue
            cool_down()
            rows, error = catch_oom(measure_heads, phase, context)
            table.append(rows or [{"phase": phase, "context": context, "status": "oom", "error": error}])
            release_memory()
            print(f"   mha_gqa_mqa {phase} context={context} {'OOM' if error else 'ok'}", flush=True)
            if error:
                break


# --- F: the existing INT8 experiment ---
def benchmark_int8(model):
    table = Table("int8_quantization", INT8_FIELDS)
    if table.rows():
        return
    pp, steps = precision_perplexity, CONFIG["int8_quantization"]["new_tokens"]
    model.set_attn_implementation(CONFIG["int8_quantization"]["attention"])
    tokenizer = pp.AutoTokenizer.from_pretrained(pp.MODEL_NAME)
    input_ids = tokenizer(pp.PROMPT, return_tensors="pt").input_ids.to(DEVICE)
    prompt_len = input_ids.shape[1]
    sequence, fp16 = pp.generate_fp16_reference(model, input_ids, steps)
    naive, naive_wrong = pp.evaluate_under_int8_cache(model, sequence, prompt_len)
    v2, v2_wrong, store = pp.evaluate_under_int8_cache_v2(model, sequence, prompt_len)
    v2_bytes, fp16_bytes = pp.measure_int8_scheme_bytes(store, model.dtype)
    # Naive scheme: the same INT8 values, but one FP32 scale per K or V tensor.
    naive_bytes = sum(t.nbytes for layer in store for t in (layer[0], layer[2])) + 4 * 2 * len(store)
    base = math.exp(-sum(fp16) / steps)
    rows = []
    for method, logprobs, wrong, stored in (
        ("fp16_reference", fp16, 0, fp16_bytes), ("naive_int8", naive, naive_wrong, naive_bytes),
        ("per_token_int8", v2, v2_wrong, v2_bytes),
    ):
        ppl = math.exp(-sum(logprobs) / steps)
        rows.append({"method": method, "perplexity": ppl, "relative_difference_pct": 100 * (ppl / base - 1),
                     "argmax_disagreements": wrong, "steps": steps, "stored_bytes": stored,
                     "fp16_equivalent_bytes": fp16_bytes, "reduction": fp16_bytes / stored})
    per_step = Table("int8_logprobs", ["step", "token", "fp16_reference", "naive_int8", "per_token_int8"])
    per_step.append([dict(zip(per_step.fields, (i, sequence[0, prompt_len + i].item(), *values)))
                     for i, values in enumerate(zip(fp16, naive, v2, strict=True))])
    table.append(rows)
    print(f"   int8 continuation: {tokenizer.decode(sequence[0, prompt_len:])!r}")


def command_output(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def write_metadata(model):
    from huggingface_hub import try_to_load_from_cache
    import transformers

    name = cache_vs_no_cache.MODEL_NAME
    config_path = try_to_load_from_cache(name, "config.json")
    gpu = command_output("nvidia-smi", "--format=csv,noheader", "--query-gpu=name,driver_version,memory.total,memory.used,"
                         "temperature.gpu,clocks.sm,clocks.max.sm,utilization.gpu")
    run = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "commit": command_output("git", "rev-parse", "HEAD"), "branch": command_output("git", "branch", "--show-current"),
        "uncommitted": command_output("git", "status", "--porcelain").splitlines(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(".").glob("*.py"))},
        "gpu_at_start": gpu, "vram_free_mb_at_start": torch.cuda.mem_get_info()[0] / MB,
    }
    path = OUT / "environment.json"
    old = json.loads(path.read_text()) if path.exists() else {"runs": []}
    path.write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(), "vram_total_mb": torch.cuda.mem_get_info()[1] / MB, "cpu": platform.processor(),
        "os": platform.platform(), "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "model": name,
        "model_revision": Path(config_path).parent.name if isinstance(config_path, str) else None,
        "model_dtype": str(model.dtype), "runs": old["runs"] + [run],
    }, indent=2))
    (OUT / "benchmark_config.json").write_text(json.dumps(CONFIG, indent=2))


def main(only=None, cpus=None):
    if cpus:
        pin_to_cpus(*cpus)
    OUT.mkdir(parents=True, exist_ok=True)
    model = cache_vs_no_cache.load_model(NATIVE)
    write_metadata(model)
    a, d, e = (CONFIG[n] for n in ("cache_vs_no_cache", "batch_scaling", "context_scaling"))
    benchmarks = {
        "A": lambda: (sweep_model("cache_vs_no_cache", model, [(n, 1) for n in a["context_lengths"]],
                                  ["cached", "uncached"], a["new_tokens"]), find_mismatches(model)),
        "D": lambda: sweep_model("batch_scaling", model, [(d["context_length"], b) for b in d["batches"]],
                                 ["cached"], d["new_tokens"]),
        "E": lambda: sweep_model("context_scaling", model, [(n, 1) for n in e["context_lengths"]],
                                 ["cached"], e["new_tokens"]),
        "F": lambda: benchmark_int8(model),
        "B": benchmark_cache_updates,
        "C": benchmark_heads,
    }
    for name in only or benchmarks:
        print(f"== {name} {datetime.now():%H:%M:%S}", flush=True)
        if name in "BC" and model is not None:
            model = None  # these don't use the model; free its memory
        release_memory()
        try:
            benchmarks[name]()
        except Exception:  # keep the error and carry on with the independent benchmarks
            with open(OUT / "errors.txt", "a", encoding="utf-8") as f:
                f.write(f"{datetime.now().isoformat()} benchmark {name}\n{traceback.format_exc()}\n")
            traceback.print_exc()
    print(f"== finished {datetime.now():%H:%M:%S}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=list("ADEFBC"), help="run only these benchmarks (default: all)")
    parser.add_argument("--cpus", nargs=2, type=int, metavar=("FIRST", "LAST"), help="pin to these logical CPUs")
    arguments = parser.parse_args()
    main(arguments.only, arguments.cpus)
