"""Profile CUDA vs CPU maximin A/D on frozen S1-M2 (#2211)."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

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


def _op_row(evt) -> dict:
    cuda_us = float(
        getattr(evt, "self_device_time_total", None)
        if getattr(evt, "self_device_time_total", None) is not None
        else getattr(evt, "self_cuda_time_total", 0.0)
    )
    return {
        "name": str(evt.key),
        "calls": int(evt.count),
        "self_cuda_ms": cuda_us / 1000.0,
        "self_cpu_ms": float(evt.self_cpu_time_total) / 1000.0,
        "cuda_total_ms": float(
            getattr(evt, "device_time_total", None)
            if getattr(evt, "device_time_total", None) is not None
            else getattr(evt, "cuda_time_total", 0.0)
        )
        / 1000.0,
        "cpu_total_ms": float(evt.cpu_time_total) / 1000.0,
    }


def _meta(res: dict, wall_s: float) -> dict:
    le = res.get("_lazy_evals")
    return {
        "wall_s": wall_s,
        "iterations": int(res["iterations"]),
        "ratio_bound": float(res["ratio_bound"]),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "reason": str(res["reason"]),
        "screened": int(res["screened"]) if "screened" in res else None,
        "lazy_evaluated": int(res["lazy_evaluated"]) if "lazy_evaluated" in res else None,
        "lazy_evals": list(le) if le else None,
    }


def _merge_prof(agg: dict[str, dict], prof) -> None:
    for evt in prof.key_averages(group_by_input_shape=False):
        r = _op_row(evt)
        cur = agg.get(r["name"])
        if cur is None:
            agg[r["name"]] = r
        else:
            for k in ("calls", "self_cuda_ms", "self_cpu_ms", "cuda_total_ms", "cpu_total_ms"):
                cur[k] += r[k]


def _profile_cuda_a(F_cuda: torch.Tensor) -> dict:
    # Aggregate torch.profiler per local solve + per active-set call to stay
    # within the 12 GB Colab standard VM RAM ceiling (single full-run trace OOMs).
    torch.cuda.empty_cache()
    agg: dict[str, dict] = {}
    prof_kwargs = dict(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        with_modules=False,
    )
    orig_approx = mm_mod.approximate_design
    orig_interior = mm_mod._maximin_interior
    orig_eval = ip_mod._maximin_evaluate
    orig_screen_a = ip_mod._maximin_screen_a
    orig_lazy = ip_mod._maximin_lazy_upper
    active = False

    def _prof_wrap(fn):
        def wrapped(*args, **kwargs):
            nonlocal active
            if active:
                return fn(*args, **kwargs)
            active = True
            try:
                with profile(**prof_kwargs) as p:
                    out = fn(*args, **kwargs)
                _merge_prof(agg, p)
                return out
            finally:
                active = False

        return wrapped

    mm_mod.approximate_design = _prof_wrap(orig_approx)
    mm_mod._maximin_interior = _prof_wrap(orig_interior)
    ip_mod._maximin_evaluate = _prof_wrap(orig_eval)
    ip_mod._maximin_screen_a = _prof_wrap(orig_screen_a)
    ip_mod._maximin_lazy_upper = _prof_wrap(orig_lazy)
    try:
        _sync("cuda")
        t0 = time.perf_counter()
        res = maximin_design(F_cuda, "A", method="interior", screen=True)
        _sync("cuda")
        wall_s = time.perf_counter() - t0
    finally:
        mm_mod.approximate_design = orig_approx
        mm_mod._maximin_interior = orig_interior
        ip_mod._maximin_evaluate = orig_eval
        ip_mod._maximin_screen_a = orig_screen_a
        ip_mod._maximin_lazy_upper = orig_lazy
    rows = list(agg.values())
    top_cuda = sorted(rows, key=lambda r: r["self_cuda_ms"], reverse=True)[:15]
    top_cpu = sorted(rows, key=lambda r: r["self_cpu_ms"], reverse=True)[:15]
    return {
        **_meta(res, wall_s),
        "top_15_self_cuda": top_cuda,
        "top_15_self_cpu": top_cpu,
    }


@contextmanager
def _phase_timer(device: str):
    phases = [
        "local_solves",
        "maximin_interior",
        "maximin_evaluate",
        "screening",
        "lazy_upper_bound",
    ]
    containers = ["_maximin_locals", "_maximin_active_set"]
    stats = {
        k: {"calls": 0, "inclusive_s": 0.0, "exclusive_s": 0.0}
        for k in phases + containers
    }
    stack: list[list] = []

    def wrap(phase: str, fn):
        def wrapped(*args, **kwargs):
            _sync(device)
            t0 = time.perf_counter()
            frame = [phase, 0.0]
            stack.append(frame)
            try:
                return fn(*args, **kwargs)
            finally:
                _sync(device)
                dt = time.perf_counter() - t0
                stack.pop()
                if stack:
                    stack[-1][1] += dt
                s = stats[phase]
                s["calls"] += 1
                s["inclusive_s"] += dt
                s["exclusive_s"] += dt - frame[1]

        return wrapped

    patches = [
        (mm_mod, "approximate_design", "local_solves"),
        (mm_mod, "_maximin_interior", "maximin_interior"),
        (mm_mod, "_maximin_locals", "_maximin_locals"),
        (mm_mod, "_maximin_active_set", "_maximin_active_set"),
        (ip_mod, "_maximin_evaluate", "maximin_evaluate"),
        (mm_mod, "_maximin_evaluate", "maximin_evaluate"),
        (ip_mod, "_maximin_screen", "screening"),
        (ip_mod, "_maximin_screen_a", "screening"),
        (ip_mod, "_maximin_lazy_upper", "lazy_upper_bound"),
        (ip_mod, "_score_envelope", "lazy_upper_bound"),
    ]
    originals = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in patches]
    for (mod, attr, phase), (_, _, orig) in zip(patches, originals):
        setattr(mod, attr, wrap(phase, orig))
    try:
        yield stats
    finally:
        for mod, attr, orig in originals:
            setattr(mod, attr, orig)


def _run_phased(F: torch.Tensor, crit: str, device: str) -> dict:
    with _phase_timer(device) as stats:
        _sync(device)
        t0 = time.perf_counter()
        res = maximin_design(F, crit, method="interior", screen=True)
        _sync(device)
        wall_s = time.perf_counter() - t0
    phase_keys = [
        "local_solves",
        "maximin_interior",
        "maximin_evaluate",
        "screening",
        "lazy_upper_bound",
    ]
    excl_sum = sum(stats[k]["exclusive_s"] for k in phase_keys)
    return {
        "device": device,
        "criterion": crit,
        "screen": True,
        **_meta(res, wall_s),
        "phases": {k: stats[k] for k in phase_keys},
        "containers": {
            "_maximin_locals": stats["_maximin_locals"],
            "_maximin_active_set": stats["_maximin_active_set"],
        },
        "unattributed_s": wall_s - excl_sum,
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
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]

    F_cpu = load_case("S1-M2")
    F_cuda = F_cpu.cuda()

    print("Warm-up CUDA A screen=True...", flush=True)
    _ = maximin_design(F_cuda, "A", method="interior", screen=True)
    _sync("cuda")

    phased = []
    out = {
        "library_sha": sha,
        "host": {
            "gpu": gpu_name,
            "driver": driver,
            "cpu": platform.processor(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cpu_threads": torch.get_num_threads(),
        },
        "s1_check": chk.stdout.strip().splitlines(),
        "profiler_cuda_A": None,
        "phased": phased,
    }
    res_path = out_dir / "results.json"

    for label, F, crit, device in (
        ("cuda_A", F_cuda, "A", "cuda"),
        ("cuda_D", F_cuda, "D", "cuda"),
        ("cpu_A", F_cpu, "A", "cpu"),
    ):
        print(f"Running phased {label} screen=True...", flush=True)
        r = _run_phased(F, crit, device)
        phased.append(r)
        res_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"  wall={r['wall_s']:.3f}s rb={r['ratio_bound']:.9f} reason={r['reason']}", flush=True)
        for k, v in r["phases"].items():
            print(
                f"    {k:18s} calls={v['calls']:3d} incl={v['inclusive_s']:7.3f}s excl={v['exclusive_s']:7.3f}s",
                flush=True,
            )

    del F_cpu
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("Profiling CUDA A screen=True with torch.profiler...", flush=True)
    prof_a = _profile_cuda_a(F_cuda)
    print(f"  profiler wall={prof_a['wall_s']:.3f}s rb={prof_a['ratio_bound']:.9f}", flush=True)
    out["profiler_cuda_A"] = prof_a
    res_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {res_path}", flush=True)


if __name__ == "__main__":
    main()
