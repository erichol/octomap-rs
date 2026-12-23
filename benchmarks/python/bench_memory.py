#!/usr/bin/env python3
"""Peak OS memory (RSS) per workload: C++ OctoMap vs octomap-rs on 1 and 8 cores.

Each workload runs alone in a fresh process under `/usr/bin/time` (macOS `-l`, Linux `-v`),
so the number is the whole process's peak, exactly like `bench_mcap.py`.

    cargo build --release --example bench_memory
    python3 benchmarks/python/bench_memory.py      # run from the repo root
"""

import os
import platform
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CPP = ROOT / "verification/golden-master/build/bench_memory"
RS = ROOT / "target/release/examples/bench_memory"
WORKLOADS = ["freiburg_2cm", "decay", "esdf", "castray"]


def peak_mib(cmd, threads=None):
    env = os.environ.copy()
    if threads:
        env["RAYON_NUM_THREADS"] = str(threads)
    flag = "-l" if platform.system() == "Darwin" else "-v"
    p = subprocess.run(["/usr/bin/time", flag, *cmd], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    if platform.system() == "Darwin":
        rss = int(re.search(r"(\d+)\s+maximum resident set size", p.stderr).group(1)) / 2**20
    else:
        rss = int(re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", p.stderr).group(1)) / 1024
    return rss, p.stdout.strip()


def main():
    print("| Workload | C++ OctoMap | octomap-rs 1 core | octomap-rs 8 cores | Output (C++ / rs) |")
    print("| :--- | ---: | ---: | ---: | :--- |")
    for w in WORKLOADS:
        cpp, out_c = peak_mib([str(CPP), w])
        time.sleep(2)
        r1, out_r = peak_mib([str(RS), w], threads=1)
        time.sleep(2)
        r8, _ = peak_mib([str(RS), w], threads=8)
        time.sleep(2)
        print(f"| {w} | {cpp:,.1f} MiB | {r1:,.1f} MiB | {r8:,.1f} MiB | {out_c} / {out_r} |")


if __name__ == "__main__":
    main()
