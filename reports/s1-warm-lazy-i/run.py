"""S1-M2 CUDA A warm-start outer profile + S1-M1/M2 CPU I §324 lazy on/off (#2287)."""

from __future__ import annotations

import importlib.util
import json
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

# Reuse committed #2274 profile helpers directly without copying.
_PROFILE_PATH = REPO / "reports" / "s1-cuda-a-outer-profile" / "run.py"
_spec = importlib.util.spec_from_file_location("s1_cuda_a_outer_profile", _PROFILE_PATH)
assert _spec is not None and _spec.loader is not None
_profile_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_profile_mod)

REF_2274_OUTER_S = 24.952
REF_2274_SOLVE_SUB_S = 16.160


def _run_phased_warm_compat(F: torch.Tensor, device: str) -> dict:
    """Call committed #2274 _run_phased while forwarding #2283 (w0, lam0) warm-start args.

    #2274's wrapped_solve_sub accepts (Fs, sub_tol); #2283 updated _maximin_active_set
    to call solve_sub(Fs, sub_tol, w0, lam_prev). This adapter preserves #2274's exact
    phase timers without modifying reports/s1-cuda-a-outer-profile/run.py.
    """
    orig_as = mm_mod._maximin_active_set
    orig_mi = mm_mod._maximin_interior
    pending: dict[str, torch.Tensor | None] = {"w0": None, "lam0": None}

    def shim_active_set(F_, criterion, B, local, bounds, init_support, solve_sub, tol, **kwargs):
        def compat_solve_sub(Fs, sub_tol, w0=None, lam0=None):
            pending["w0"] = None if w0 is None else w0.to("cpu")
            pending["lam0"] = None if lam0 is None else lam0.to("cpu")
            try:
                return solve_sub(Fs, sub_tol)
            finally:
                pending["w0"] = None
                pending["lam0"] = None

        return orig_as(
            F_, criterion, B, local, bounds, init_support, compat_solve_sub, tol, **kwargs
        )

    def shim_interior(Fs, criterion, B, local, bounds, sub_tol, max_iter, w0=None, lam0=None):
        if w0 is None and pending["w0"] is not None:
            w0 = pending["w0"]
        if lam0 is None and pending["lam0"] is not None:
            lam0 = pending["lam0"]
        return orig_mi(Fs, criterion, B, local, bounds, sub_tol, max_iter, w0=w0, lam0=lam0)

    mm_mod._maximin_active_set = shim_active_set
    mm_mod._maximin_interior = shim_interior
    try:
        return _profile_mod._run_phased(F, device)
    finally:
        mm_mod._maximin_active_set = orig_as
        mm_mod._maximin_interior = orig_mi


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _make_b(k: int) -> torch.Tensor:
    base = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64)
    return base.unsqueeze(0).expand(k, 2, 2).clone()


def _meta_i(res: dict, wall_s: float, cpu_s: float, lazy_on: bool, lazy_min_m: int) -> dict:
    le = res.get("_lazy_evals")
    return {
        "lazy_on": lazy_on,
        "lazy_min_m": lazy_min_m,
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "iterations": int(res["iterations"]),
        "ratio_bound": float(res["ratio_bound"]),
        "ratio_bound_certified": (
            float(res["ratio_bound_certified"]) if "ratio_bound_certified" in res else None
        ),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "reason": str(res["reason"]),
        "screened": int(res["screened"]) if "screened" in res else None,
        "lazy_evaluated": int(res["lazy_evaluated"]) if "lazy_evaluated" in res else None,
        "lazy_evals": list(le) if le else None,
    }


def _run_i(F: torch.Tensor, B: torch.Tensor, lazy_on: bool) -> dict:
    default_min_m = ip_mod._LAZY_MIN_M
    target_min_m = default_min_m if lazy_on else 10**9
    ip_mod._LAZY_MIN_M = target_min_m
    try:
        t0 = time.perf_counter()
        c0 = time.process_time()
        res = maximin_design(F, "I", B=B, method="interior", screen=True)
        cpu_s = time.process_time() - c0
        wall_s = time.perf_counter() - t0
    finally:
        ip_mod._LAZY_MIN_M = default_min_m
    return _meta_i(res, wall_s, cpu_s, lazy_on, target_min_m)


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
    assert "Verified 5 frozen S1 inputs." in chk.stdout, chk.stdout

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

    default_lazy_min_m = int(ip_mod._LAZY_MIN_M)

    # Run 1: S1-M2 A CUDA (warm-up discarded, then imported _run_phased).
    F_m2 = load_case("S1-M2")
    F_m2_cuda = F_m2.cuda()
    print("Warming up CUDA A on S1-M2...", flush=True)
    _ = maximin_design(F_m2_cuda, "A", method="interior", screen=True)
    _profile_mod._sync("cuda")

    print("Profiling CUDA A on S1-M2 (imported #2274 _run_phased + warm-start compat adapter)...", flush=True)
    c0 = time.process_time()
    cuda_a = _run_phased_warm_compat(F_m2_cuda, "cuda")
    cuda_a["cpu_s"] = time.process_time() - c0
    solve_sub_s = cuda_a["phases"]["solve_sub"]["inclusive_s"]
    print(
        f"CUDA A: wall={cuda_a['wall_s']:.3f}s cpu={cuda_a['cpu_s']:.3f}s "
        f"outer={cuda_a['wall_minus_locals_s']:.3f}s solve_sub={solve_sub_s:.3f}s "
        f"cert={cuda_a['ratio_bound_certified']}",
        flush=True,
    )

    # Free GPU tensor before CPU runs.
    del F_m2_cuda
    torch.cuda.empty_cache()

    # Run 2: S1-M1 and S1-M2 I, Colab CPU, 1 thread.
    F_m1 = load_case("S1-M1")
    B_m1 = _make_b(F_m1.shape[0])
    B_m2 = _make_b(F_m2.shape[0])

    print("Warming up CPU I on S1-M1 (discarded)...", flush=True)
    _ = maximin_design(F_m1, "I", B=B_m1, method="interior", screen=True)

    print("Running S1-M1 I (lazy OFF)...", flush=True)
    m1_i_off = _run_i(F_m1, B_m1, lazy_on=False)
    print(f"  S1-M1 I off: wall={m1_i_off['wall_s']:.3f}s cpu={m1_i_off['cpu_s']:.3f}s iter={m1_i_off['iterations']}", flush=True)

    print("Running S1-M1 I (lazy ON)...", flush=True)
    m1_i_on = _run_i(F_m1, B_m1, lazy_on=True)
    print(f"  S1-M1 I on:  wall={m1_i_on['wall_s']:.3f}s cpu={m1_i_on['cpu_s']:.3f}s iter={m1_i_on['iterations']} evals={m1_i_on['lazy_evals']}", flush=True)

    print("Running S1-M2 I (lazy OFF)...", flush=True)
    m2_i_off = _run_i(F_m2, B_m2, lazy_on=False)
    print(f"  S1-M2 I off: wall={m2_i_off['wall_s']:.3f}s cpu={m2_i_off['cpu_s']:.3f}s iter={m2_i_off['iterations']}", flush=True)

    print("Running S1-M2 I (lazy ON)...", flush=True)
    m2_i_on = _run_i(F_m2, B_m2, lazy_on=True)
    print(f"  S1-M2 I on:  wall={m2_i_on['wall_s']:.3f}s cpu={m2_i_on['cpu_s']:.3f}s iter={m2_i_on['iterations']} evals={m2_i_on['lazy_evals']}", flush=True)

    # Pre-registered checks P1-P4.
    p1_ok = solve_sub_s <= 0.8 * REF_2274_SOLVE_SUB_S
    p2_ok = (
        cuda_a["reason"] == "certified"
        and cuda_a["ratio_bound_certified"] is not None
        and cuda_a["ratio_bound_certified"] >= 1.0 - 1e-6
    )
    p3_ok = m2_i_on["wall_s"] <= 0.8 * m2_i_off["wall_s"]
    d_m1_rb = abs(m1_i_on["ratio_bound_certified"] - m1_i_off["ratio_bound_certified"])
    d_m1_we = abs(m1_i_on["worst_efficiency_lower"] - m1_i_off["worst_efficiency_lower"])
    d_m2_rb = abs(m2_i_on["ratio_bound_certified"] - m2_i_off["ratio_bound_certified"])
    d_m2_we = abs(m2_i_on["worst_efficiency_lower"] - m2_i_off["worst_efficiency_lower"])
    p4_ok = max(d_m1_rb, d_m1_we, d_m2_rb, d_m2_we) <= 1e-12

    out = {
        "issue": 2287,
        "git_sha": sha,
        "cases_check": chk.stdout.strip(),
        "lazy_switch": "torchoed.solvers.interior_point._LAZY_MIN_M",
        "lazy_default_min_m": default_lazy_min_m,
        "env": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": gpu_name,
            "driver": driver,
            "cpu_model": _cpu_model(),
            "cpu_threads": torch.get_num_threads(),
        },
        "ref_2274": {
            "outer_s": REF_2274_OUTER_S,
            "solve_sub_s": REF_2274_SOLVE_SUB_S,
        },
        "run1_cuda_a_m2": cuda_a,
        "run2_cpu_i": {
            "S1-M1": {"shape": list(F_m1.shape), "lazy_off": m1_i_off, "lazy_on": m1_i_on},
            "S1-M2": {"shape": list(F_m2.shape), "lazy_off": m2_i_off, "lazy_on": m2_i_on},
        },
        "predictions": {
            "P1": {
                "text": "run 1, solve_sub time <= 0.8 * 16.16 s (12.928 s)",
                "value_s": solve_sub_s,
                "threshold_s": 0.8 * REF_2274_SOLVE_SUB_S,
                "ratio_vs_2274": solve_sub_s / REF_2274_SOLVE_SUB_S,
                "verdict": "HIT" if p1_ok else "MISS",
            },
            "P2": {
                "text": "run 1 certifies, with ratio_bound_certified >= 1 - 1e-6",
                "reason": cuda_a["reason"],
                "ratio_bound_certified": cuda_a["ratio_bound_certified"],
                "verdict": "HIT" if p2_ok else "MISS",
            },
            "P3": {
                "text": "on S1-M2 I, the lazy-on wall is <= 0.8 * the lazy-off wall",
                "lazy_on_wall_s": m2_i_on["wall_s"],
                "lazy_off_wall_s": m2_i_off["wall_s"],
                "ratio": m2_i_on["wall_s"] / m2_i_off["wall_s"],
                "verdict": "HIT" if p3_ok else "MISS",
            },
            "P4": {
                "text": "on both I cases, ratio_bound_certified and worst_efficiency_lower for lazy on and lazy off agree to within 1e-12",
                "S1-M1_diff_ratio_bound_certified": d_m1_rb,
                "S1-M1_diff_worst_efficiency_lower": d_m1_we,
                "S1-M2_diff_ratio_bound_certified": d_m2_rb,
                "S1-M2_diff_worst_efficiency_lower": d_m2_we,
                "max_diff": max(d_m1_rb, d_m1_we, d_m2_rb, d_m2_we),
                "verdict": "HIT" if p4_ok else "MISS",
            },
        },
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for k, v in out["predictions"].items():
        print(f"{k}: {v['verdict']}", flush=True)
    print(f"Wrote {res_path}", flush=True)


if __name__ == "__main__":
    main()
