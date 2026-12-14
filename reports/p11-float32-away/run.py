"""Measure away-step Frank-Wolfe float32 search + float64 finish on the same CPU (#1784)."""

import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import time

import torch
import torchoed.solvers.approximate as approx_mod
from torchoed import approximate_design

SEED = 1784
TOL = 1e-4
THREADS = 8
WARMUP_SINGLE_THRESHOLD = 120.0
ROW_LIMIT = 600.0
TOTAL_LIMIT = 1800.0


def _run_once(F, gram):
    orig_f32 = approx_mod._away_float32
    orig_f64 = approx_mod._frank_wolfe_design
    stats = {"f32_s": 0.0, "f32_it": 0, "f64_s": 0.0, "f64_it": 0}

    def wrapped_f32(*args, **kwargs):
        t0 = time.perf_counter()
        w, used = orig_f32(*args, **kwargs)
        stats["f32_s"] = time.perf_counter() - t0
        stats["f32_it"] = int(used)
        return w, used

    def wrapped_f64(*args, **kwargs):
        t0 = time.perf_counter()
        res = orig_f64(*args, **kwargs)
        stats["f64_s"] = time.perf_counter() - t0
        stats["f64_it"] = int(res["iterations"])
        return res

    approx_mod._away_float32 = wrapped_f32
    approx_mod._frank_wolfe_design = wrapped_f64
    try:
        t0 = time.perf_counter()
        result = approximate_design(F, "D", method="away", gram=gram, tol=TOL)
        wall = time.perf_counter() - t0
    finally:
        approx_mod._away_float32 = orig_f32
        approx_mod._frank_wolfe_design = orig_f64

    return {
        "wall": wall,
        "f32_s": stats["f32_s"],
        "f32_it": stats["f32_it"],
        "f64_s": stats["f64_s"],
        "f64_it": stats["f64_it"],
        "bound": float(result["efficiency_bound"]),
    }


def worker(m, gram):
    torch.set_num_threads(THREADS)
    F = torch.randn(m, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(SEED))
    warmup = _run_once(F, gram)
    if warmup["wall"] > WARMUP_SINGLE_THRESHOLD:
        runs = [warmup]
        mode = "single run"
    else:
        runs = [_run_once(F, gram) for _ in range(3)]
        mode = "median of 3"
    wall = median(r["wall"] for r in runs)
    f32_s = median(r["f32_s"] for r in runs)
    f64_s = median(r["f64_s"] for r in runs)
    last = runs[-1]
    f32_it = last["f32_it"]
    f64_it = last["f64_it"]
    print(json.dumps({
        "wall": wall,
        "mode": mode,
        "f32_it": f32_it,
        "f64_it": f64_it,
        "f32_spi": (f32_s / f32_it) if f32_it > 0 else None,
        "f64_spi": (f64_s / f64_it) if f64_it > 0 else None,
        "bound": last["bound"],
    }))


def _fmt_spi(val):
    return "—" if val is None else f"{val:.4g}"


def _cpu_model():
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def main():
    t_all = time.monotonic()
    head = subprocess.check_output(["git", "rev-parse", "origin/main"], text=True).strip()
    cpu_count = os.cpu_count()
    lines = [
        "# P11 away-step Frank-Wolfe float32 search and float64 finish (§246, §253)",
        "",
        f"Host: {_cpu_model()} ({cpu_count} logical CPUs), {platform.platform()}, "
        f"Python {platform.python_version()}, Torch {torch.__version__}, {THREADS} Torch threads, "
        f"git base `{head}`, unloaded single-benchmark workstation run.",
        "",
        f"Command: `.venv/Scripts/python.exe reports/p11-float32-away/run.py` "
        f"(seeded `torch.randn(m, 10)` float64, seed={SEED}, `tol={TOL:g}`). "
        "Each row runs one warm-up plus the median of 3 timed calls when warm-up <= 120 s; "
        "otherwise the warm-up is recorded as a single run. Per-row limit 600 s, total <= 30 min.",
        "",
        "| Candidates (m) | Gram | Wall time (s) | Float32 iters | Finish iters | Float32 s/iter | Finish s/iter | Final efficiency_bound |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    completed = {}
    for m in (10_000, 100_000):
        for gram in ("float64", "float32"):
            remaining = TOTAL_LIMIT - (time.monotonic() - t_all)
            budget = min(ROW_LIMIT, remaining)
            t_row = time.monotonic()
            try:
                if budget <= 0:
                    raise subprocess.TimeoutExpired("", 0)
                out = subprocess.check_output(
                    [sys.executable, __file__, str(m), gram], text=True, timeout=budget
                )
                row = json.loads(out)
                wall_str = f"{row['wall']:.4g} ({row['mode']})"
                line = (
                    f"| {m:,} | {gram} | {wall_str} | {row['f32_it']} | {row['f64_it']} | "
                    f"{_fmt_spi(row['f32_spi'])} | {_fmt_spi(row['f64_spi'])} | {row['bound']:.9f} |"
                )
                completed.setdefault(m, {})[gram] = row["wall"]
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - t_row
                line = f"| {m:,} | {gram} | NOT_RUN ({elapsed:.1f} s elapsed) | — | — | — | — | — |"
            lines.append(line)
            print(line, flush=True)

    both = [m for m in (10_000, 100_000) if len(completed.get(m, {})) == 2]
    if both:
        m_max = max(both)
        t64 = completed[m_max]["float64"]
        t32 = completed[m_max]["float32"]
        ratio = t64 / t32
        if ratio > 1.0:
            verdict = f"At m = {m_max:,}, gram='float32' achieved a {ratio:.3g}x wall-time speed-up over gram='float64' ({t32:.4g} s vs {t64:.4g} s)."
        else:
            verdict = f"At m = {m_max:,}, gram='float32' showed no wall-time speed-up over gram='float64' ({t32:.4g} s vs {t64:.4g} s, {ratio:.3g}x)."
    else:
        verdict = "No candidate size completed both gram='float64' and gram='float32' within the CPU budget."
    lines.extend(["", verdict])
    Path(__file__).with_name("summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(int(sys.argv[1]), sys.argv[2])
    else:
        main()
