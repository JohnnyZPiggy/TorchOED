"""Measure the float32 search and float64 finish on the same CPU."""

import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import time

import torch
from torchoed import approximate_design
from torchoed.solvers.multiplicative import _multiplicative_float32

MAIN = "64f022fd8d73261da7f529eefa79ded61d1230be"


def worker(m, gram):
    torch.set_num_threads(8)
    F = torch.randn(m, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(1738))
    timings = []
    for _ in range(4):
        start = time.perf_counter()
        result = approximate_design(F, method="multiplicative", gram=gram, tol=1e-6)
        timings.append(time.perf_counter() - start)
    used = _multiplicative_float32(F, 1e-6, result["iterations"], None)[1] if gram == "float32" else 0
    print(json.dumps([median(timings[1:]), used, result["iterations"] - used, result["efficiency_bound"]]))


def main():
    start = time.monotonic()
    lines = ["# P11 float32 Gram search and float64 finish", "",
             f"{platform.processor()}, {platform.platform()}, Python {platform.python_version()}, "
             f"Torch {torch.__version__}, main {MAIN}, eight Torch threads.", "",
             "Run python reports/p11-float32-multiplicative/run.py with TorchOED importable. "
             "Seed 1738, tol=1e-6. Each measured row is a median of three after one warm-up.",
             "Rows have a 285 s per-method limit and share a 19-minute aggregate budget.", "",
             "| Candidates | Gram | Median seconds | Float32 updates | Float64 updates | Final bound |",
             "|---:|---|---:|---:|---:|---:|"]
    largest = {}
    for m in (100_000, 1_000_000):
        for method in ("float64", "float32"):
            budget = min(285, 1150 - (time.monotonic() - start))
            try:
                if budget <= 0:
                    raise subprocess.TimeoutExpired("", 0)
                row = json.loads(subprocess.check_output(
                    [sys.executable, __file__, str(m), method], text=True, timeout=budget))
                cells = " | ".join(f"{item:.9g}" for item in row)
                if m == 1_000_000:
                    largest[method] = row[0]
            except subprocess.TimeoutExpired:
                cells = f"NOT_RUN ({max(budget, 0):.0f} s limit) | — | — | —"
            lines.append(f"| {m} | {method} | {cells} |")
            print(lines[-1], flush=True)
    if len(largest) == 2:
        ratio = largest["float64"] / largest["float32"]
        lines.extend(["", f"At one million candidates the float64/float32 time ratio was {ratio:.3g}."])
    else:
        lines.extend(["", "Speed-up at one million candidates could not be measured within the CPU budget."])
    Path(__file__).with_name("summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(int(sys.argv[1]), sys.argv[2])
    else:
        main()
