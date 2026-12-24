"""Outer-loop phase profile of CUDA vs CPU maximin A on frozen S1-M2 (#2259)."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from benchmarks.s1.cases import load_case
from torchoed import maximin_design
import torchoed.solvers.interior_point as ip_mod
import torchoed.solvers.maximin as mm_mod


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _meta(res: dict, wall_s: float) -> dict:
    le = res.get("_lazy_evals")
    return {
        "wall_s": wall_s,
        "iterations": int(res["iterations"]),
        "ratio_bound": float(res["ratio_bound"]),
        "ratio_bound_certified": (
            float(res["ratio_bound_certified"])
            if "ratio_bound_certified" in res
            else None
        ),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "reason": str(res["reason"]),
        "screened": int(res["screened"]) if "screened" in res else None,
        "lazy_evaluated": int(res["lazy_evaluated"]) if "lazy_evaluated" in res else None,
        "lazy_evals": list(le) if le else None,
    }


@contextmanager
def _phase_timer(device: str):
    names = [
        "_maximin_locals",
        "_maximin_active_set",
        "solve_sub",
        "cert_eval_outer",
        "cert_eval_sub",
        "cert_eval_total",
        "_maximin_screen_a",
        "_maximin_ratio_certified_a",
        "_maximin_lazy_upper",
        "_score_envelope",
    ]
    stats = {k: {"calls": 0, "inclusive_s": 0.0} for k in names}
    in_solve_sub = 0

    def record(name: str, dt: float) -> None:
        s = stats[name]
        s["calls"] += 1
        s["inclusive_s"] += dt

    def wrap(name: str, fn):
        def wrapped(*args, **kwargs):
            _sync(device)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                _sync(device)
                record(name, time.perf_counter() - t0)

        return wrapped

    def wrap_eval(fn):
        def wrapped(*args, **kwargs):
            _sync(device)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                _sync(device)
                dt = time.perf_counter() - t0
                record("cert_eval_total", dt)
                record("cert_eval_sub" if in_solve_sub else "cert_eval_outer", dt)

        return wrapped

    orig_active_set = mm_mod._maximin_active_set

    def wrap_active_set(F, criterion, B, local, bounds, init_support, solve_sub, tol, **kwargs):
        def wrapped_solve_sub(Fs, sub_tol):
            nonlocal in_solve_sub
            _sync(device)
            t0 = time.perf_counter()
            in_solve_sub += 1
            try:
                return solve_sub(Fs, sub_tol)
            finally:
                in_solve_sub -= 1
                _sync(device)
                record("solve_sub", time.perf_counter() - t0)

        _sync(device)
        t0 = time.perf_counter()
        try:
            return orig_active_set(
                F, criterion, B, local, bounds, init_support, wrapped_solve_sub, tol, **kwargs
            )
        finally:
            _sync(device)
            record("_maximin_active_set", time.perf_counter() - t0)

    patches = [
        (mm_mod, "_maximin_locals", wrap("_maximin_locals", mm_mod._maximin_locals)),
        (mm_mod, "_maximin_active_set", wrap_active_set),
        (ip_mod, "_maximin_evaluate", wrap_eval(ip_mod._maximin_evaluate)),
        (ip_mod, "_maximin_screen_a", wrap("_maximin_screen_a", ip_mod._maximin_screen_a)),
        (
            ip_mod,
            "_maximin_ratio_certified_a",
            wrap("_maximin_ratio_certified_a", ip_mod._maximin_ratio_certified_a),
        ),
        (
            ip_mod,
            "_maximin_lazy_upper",
            wrap("_maximin_lazy_upper", ip_mod._maximin_lazy_upper),
        ),
        (ip_mod, "_score_envelope", wrap("_score_envelope", ip_mod._score_envelope)),
    ]
    originals = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in patches]
    for mod, attr, repl in patches:
        setattr(mod, attr, repl)
    try:
        yield stats
    finally:
        for mod, attr, orig in originals:
            setattr(mod, attr, orig)


def _run_phased(F: torch.Tensor, device: str) -> dict:
    with _phase_timer(device) as stats:
        _sync(device)
        t0 = time.perf_counter()
        res = maximin_design(F, "A", method="interior", screen=True)
        _sync(device)
        wall_s = time.perf_counter() - t0

    locals_s = stats["_maximin_locals"]["inclusive_s"]
    outer_s = wall_s - locals_s
    sub_plus_cert_outer_s = (
        stats["solve_sub"]["inclusive_s"] + stats["cert_eval_outer"]["inclusive_s"]
    )
    h1_frac = (sub_plus_cert_outer_s / outer_s) if outer_s > 0 else 0.0
    other_outer_s = outer_s - (
        sub_plus_cert_outer_s
        + stats["_maximin_screen_a"]["inclusive_s"]
        + stats["_maximin_ratio_certified_a"]["inclusive_s"]
        + stats["_maximin_lazy_upper"]["inclusive_s"]
        + stats["_score_envelope"]["inclusive_s"]
    )
    return {
        "device": device,
        "criterion": "A",
        "method": "interior",
        "screen": True,
        **_meta(res, wall_s),
        "phases": stats,
        "wall_minus_locals_s": outer_s,
        "solve_sub_plus_cert_outer_s": sub_plus_cert_outer_s,
        "solve_sub_plus_cert_outer_frac": h1_frac,
        "other_outer_s": other_outer_s,
    }


def _run_pytest() -> dict:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_maximin_locals_warm.py",
        "tests/test_fw_initial_weights_sum.py",
        "-v",
    ]
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    return {
        "command": "PYTHONPATH=src " + " ".join(cmd),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def main() -> None:
    torch.set_num_threads(1)
    out_dir = Path(__file__).resolve().parent
    chk = subprocess.run(
        [sys.executable, str(REPO / "benchmarks/s1/cases.py"), "--check"],
        capture_output=True,
        text=True,
        check=True,
    )
    print(chk.stdout, end="", flush=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    assert torch.cuda.is_available(), "CUDA not available"
    gpu_name = torch.cuda.get_device_name(0)
    driver = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .splitlines()[0]
    )

    print("Running CUDA tests...", flush=True)
    test_res = _run_pytest()
    print(test_res["stdout"], flush=True)
    if test_res["stderr"]:
        print(test_res["stderr"], file=sys.stderr, flush=True)

    F_cpu = load_case("S1-M2")
    F_cuda = F_cpu.cuda()

    print("Warming up CUDA A...", flush=True)
    _ = maximin_design(F_cuda, "A", method="interior", screen=True)
    _sync("cuda")

    print("Profiling CUDA A...", flush=True)
    cuda_a = _run_phased(F_cuda, "cuda")
    print(
        f"CUDA A: wall={cuda_a['wall_s']:.3f}s locals={cuda_a['phases']['_maximin_locals']['inclusive_s']:.3f}s "
        f"outer={cuda_a['wall_minus_locals_s']:.3f}s "
        f"sub+cert_outer={cuda_a['solve_sub_plus_cert_outer_s']:.3f}s "
        f"({100*cuda_a['solve_sub_plus_cert_outer_frac']:.1f}%)",
        flush=True,
    )

    print("Profiling CPU A (1 thread)...", flush=True)
    cpu_a = _run_phased(F_cpu, "cpu")
    print(
        f"CPU A: wall={cpu_a['wall_s']:.3f}s locals={cpu_a['phases']['_maximin_locals']['inclusive_s']:.3f}s "
        f"outer={cpu_a['wall_minus_locals_s']:.3f}s "
        f"sub+cert_outer={cpu_a['solve_sub_plus_cert_outer_s']:.3f}s "
        f"({100*cpu_a['solve_sub_plus_cert_outer_frac']:.1f}%)",
        flush=True,
    )

    h1_verdict = "HIT" if cuda_a["solve_sub_plus_cert_outer_frac"] >= 0.60 else "MISS"
    out = {
        "issue": 2259,
        "git_sha": sha,
        "case": "S1-M2",
        "shape": list(F_cpu.shape),
        "cases_check": chk.stdout.strip(),
        "env": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": gpu_name,
            "driver": driver,
            "cpu_threads": torch.get_num_threads(),
        },
        "tests": test_res,
        "cuda_a": cuda_a,
        "cpu_a": cpu_a,
        "h1": {
            "prediction": "On CUDA, solve_sub plus outer certificate evaluations account for >= 60% of (wall - locals).",
            "fraction": cuda_a["solve_sub_plus_cert_outer_frac"],
            "verdict": h1_verdict,
        },
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"H1: {h1_verdict} ({100*cuda_a['solve_sub_plus_cert_outer_frac']:.1f}%)", flush=True)
    print(f"Wrote {res_path}", flush=True)


if __name__ == "__main__":
    main()
