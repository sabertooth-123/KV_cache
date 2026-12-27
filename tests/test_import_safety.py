import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = [
    "attention", "batch_scaling", "cache_precision", "cache_vs_no_cache", "context_scaling", "diagnose_4096",
    "expand_kv", "final_benchmarks", "final_report", "inspect_cache", "kv_cache", "mech_interp_kv", "memory", "mha_gqa_mqa", "plot",
    "precision_perplexity", "quantization", "static_cache_experiment", "test_kv_cache", "verify_memory",
]

CHECK = """
import importlib, sys
import torch
import torch.nn.functional as F
import transformers

def fail(*args, **kwargs):
    raise AssertionError("ran work at import time")

native = F.scaled_dot_product_attention
for auto in (transformers.AutoModelForCausalLM, transformers.AutoTokenizer, transformers.AutoConfig):
    auto.from_pretrained = fail
torch.cuda.synchronize = torch.cuda.empty_cache = fail
import matplotlib.figure, matplotlib.pyplot
matplotlib.figure.Figure.savefig = matplotlib.pyplot.show = fail

for name in sys.argv[1:]:
    importlib.import_module(name)
    assert not torch.cuda.is_initialized(), f"{name} initialized CUDA"
    assert F.scaled_dot_product_attention is native, f"{name} patched PyTorch"
    assert torch.nn.functional.scaled_dot_product_attention is native

import expand_kv
expand_kv.register_expanded_kv_attention()
assert F.scaled_dot_product_attention is native
"""


def test_every_module_imports_without_side_effects():
    result = subprocess.run([sys.executable, "-c", CHECK, *MODULES], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
