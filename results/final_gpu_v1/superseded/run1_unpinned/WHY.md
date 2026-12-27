# Superseded: do not use these timings

First complete run, 2026-12-27 01:45-02:06. Windows moved the process between performance and
efficiency cores while it ran. A decode step is CPU-limited (about 20 ms/token on performance
cores, 46 on efficiency cores, same GPU work), so latencies here mix two different CPUs.
The GPU also reached 90 C and throttled at times. Memory, tokens and INT8 results are not affected.
Kept for transparency; the main results come from a rerun pinned to the performance cores.
