# Reproducibility

The setup and test commands are in the [README](../README.md#reproducibility). This page covers the exact
original environment, checking the recorded results, and running the benchmarks again.

## Original environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8,188 MiB, driver 610.62 |
| CPU | Intel Core i7-13650HX, pinned to logical CPUs 0–11 |
| System | Windows 11 (10.0.26300), plugged in, High Performance power plan |
| Python | 3.12.3. Other versions are untested; PyTorch 2.6.0 has no Python 3.14 package |
| PyTorch | 2.6.0+cu124 (CUDA 12.4) |
| Transformers | 5.17.0 |
| Other packages | huggingface_hub 1.32.0, NumPy 2.5.3, Matplotlib 3.11.2, pytest 9.2.0 |
| Model | Qwen/Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775` |

Most of this is recorded in [environment.json](../results/final_gpu_v1/environment.json).
[`requirements.txt`](../requirements.txt) pins only the packages this project uses directly.
`expand_kv.py` uses internal parts of Transformers, so another version may need changes. The tests cover this.

## Check the recorded results without a GPU

`final_report.py` recomputes the statistics, tables, figures and checks from the CSV files. It writes into
`results/final_gpu_v1/`. To keep your copy untouched, use a separate worktree:

```bash
git worktree add --detach ../KV_cache_check
cd ../KV_cache_check
python final_report.py
git status --short
```

If `git status` shows nothing, the regenerated files are identical to the recorded ones. On another system
the figures can differ slightly because of fonts, while `statistics.csv` and `tables.md` should match. To
clean up, go back to the original folder and run `git worktree remove --force ../KV_cache_check`.

The results were first committed in `7e20520`. While that commit is in the history, this command prints
nothing if the recorded files are unchanged:

```bash
git diff --stat 7e20520 -- results/final_gpu_v1
```

## Run the benchmarks again

This needs an NVIDIA GPU. The full run took about 25 minutes on the original laptop.

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct
mv results/final_gpu_v1 results/recorded_v1
python final_benchmarks.py
python final_report.py
```

- **Move the recorded results first.** The script skips configurations that are already in the CSV files
  and updates `environment.json`.
- **Model version.** The script uses the model already on your computer. Compare `model_revision` in your
  `environment.json` with the revision above.
- **Resuming.** If the run stops, start it again. It continues with the next configuration.
- **Part of the run.** `--only A D` runs selected benchmarks: A caching, D batch size, E context length,
  F INT8, B cache updates, C attention heads. `final_report.py` needs all six.
- **CPU cores.** The recorded run used `--cpus 0 11`, which are the performance cores of the original CPU.
  Leave the option out, or choose cores that suit your CPU. Mixed core types can change the timings a lot.
- **Other programs.** Close programs that use the GPU, and keep a laptop plugged in.

Expect different timings on other hardware. Cache sizes should match exactly, because they depend only on
the model and the settings.

## Source hashes

`environment.json` stores SHA-256 hashes of the scripts at the time of the run. They were taken from Windows
files with CRLF line endings, so a Linux or macOS checkout gives different hashes. Three files changed later:
`final_report.py` (figure layout and report checks), `plot.py` (output folder) and `expand_kv.py` (docstring
only). None of these changes affects a measurement.
