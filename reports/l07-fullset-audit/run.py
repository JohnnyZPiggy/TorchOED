"""L07 M6 full-set certified ratio CPU audit (#2392, items B7 & B8).

Runs maximin_design(..., method="interior", screen=True, tol=1e-6) on frozen
S1-M1 (D, A, I) and S1-M2 (D, A) with 1 CPU thread on a frozen-hash host,
recording full-set coverage checks (w.numel() == m and exact recomputation of
_maximin_ratio_certified_{d,a,i} on the full F).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = (
    Path(__file__).resolve().parents[2]
    if Path(__file__).resolve().parent.name == "l07-fullset-audit"
    else Path.cwd()
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmarks.s1.cases import load_case
from torchoed import maximin_design
from torchoed.certificates.robust import (
    _maximin_ratio_certified_a,
    _maximin_ratio_certified_d,
    _maximin_ratio_certified_i,
)
from torchoed.solvers.maximin import _maximin_locals

CAP_S = 1800.0
CASES = [
    ("S1-M1", "D"),
    ("S1-M1", "A"),
    ("S1-M1", "I"),
    ("S1-M2", "D"),
    ("S1-M2", "A"),
]


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return os.environ.get("RUN_GIT_SHA", "unknown")


def _check_frozen() -> str:
    return subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "s1" / "cases.py"), "--check"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()


def _make_B(K: int) -> torch.Tensor:
    b0 = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64)
    return b0.unsqueeze(0).expand(K, 2, 2).contiguous().clone()


def main() -> None:
    out_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("results.json")
    )
    torch.set_num_threads(1)

    t_start_wall = time.perf_counter()
    t_start_cpu = time.process_time()

    check_out = _check_frozen()
    print(f"[check]\n{check_out}", flush=True)

    cache_F: dict[str, torch.Tensor] = {}
    runs: list[dict] = []

    for case, crit in CASES:
        if case not in cache_F:
            cache_F[case] = load_case(case)
        F = cache_F[case]
        K, m, p = int(F.shape[0]), int(F.shape[1]), int(F.shape[2])
        B = _make_B(K) if crit == "I" else None

        elapsed_wall = time.perf_counter() - t_start_wall
        if elapsed_wall >= CAP_S:
            row = {
                "case": case,
                "criterion": crit,
                "m": m,
                "K": K,
                "p": p,
                "status": "NOT_RUN",
                "elapsed_wall_before_s": elapsed_wall,
            }
            runs.append(row)
            print(json.dumps(row), flush=True)
            continue

        print(f"[run] {case} {crit} (m={m}, K={K}, p={p}) ...", flush=True)
        t0_w = time.perf_counter()
        t0_c = time.process_time()
        sol = maximin_design(F, crit, B=B, method="interior", screen=True, tol=1e-6)
        w_s = time.perf_counter() - t0_w
        c_s = time.process_time() - t0_c

        w = sol["weights"]
        lam = sol["lam"]
        local, bounds = _maximin_locals(F, crit, B, 1e-9, 100_000)

        tc0_w = time.perf_counter()
        tc0_c = time.process_time()
        if crit == "D":
            recomp = float(_maximin_ratio_certified_d(F, w, lam, local, bounds))
        elif crit == "A":
            recomp = float(_maximin_ratio_certified_a(F, w, lam, local, bounds))
        else:
            recomp = float(_maximin_ratio_certified_i(F, B, w, lam, local, bounds))
        cert_w_s = time.perf_counter() - tc0_w
        cert_c_s = time.process_time() - tc0_c

        rbc = float(sol["ratio_bound_certified"])
        lazy_list = [int(x) for x in sol.get("_lazy_evals", [])]
        row = {
            "case": case,
            "criterion": crit,
            "m": m,
            "K": K,
            "p": p,
            "status": "OK",
            "wall_s": w_s,
            "cpu_s": c_s,
            "cert_recompute_wall_s": cert_w_s,
            "cert_recompute_cpu_s": cert_c_s,
            "reason": str(sol["reason"]),
            "iterations": int(sol["iterations"]),
            "ratio_bound": float(sol["ratio_bound"]),
            "ratio_bound_certified": rbc,
            "worst_efficiency_lower": float(sol["worst_efficiency_lower"]),
            "screened": int(sol["screened"]),
            "lazy_evaluated": int(sol["lazy_evaluated"]),
            "lazy_evals": lazy_list,
            "lazy_evals_mean": (
                sum(lazy_list) / len(lazy_list) if lazy_list else None
            ),
            "w_numel": int(w.numel()),
            "w_numel_eq_m": bool(w.numel() == m),
            "support_size": int((w > 0).sum().item()),
            "w_sum": float(w.sum().item()),
            "lam_sum": float(lam.sum().item()),
            "recomputed_ratio_bound_certified": recomp,
            "recomputed_exact_match": bool(recomp == rbc),
            "recomputed_abs_diff": abs(recomp - rbc),
        }
        runs.append(row)
        print(json.dumps(row), flush=True)

    total_wall = time.perf_counter() - t_start_wall
    total_cpu = time.process_time() - t_start_cpu

    payload = {
        "issue": 2392,
        "git_sha": _git_sha(),
        "args": {
            "method": "interior",
            "screen": True,
            "tol": 1e-6,
            "local_tol": 1e-9,
            "local_max_iter": 100000,
            "max_iter": 10000,
            "I_B_k": [[1.5, 0.0], [0.0, 1.0]],
        },
        "env": {
            "cpu_model": _cpu_model(),
            "gpu_model": "none",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "num_threads": torch.get_num_threads(),
        },
        "frozen_check": check_out,
        "total_wall_s": total_wall,
        "total_cpu_s": total_cpu,
        "runs": runs,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[done] wrote {out_path} wall={total_wall:.3f}s cpu={total_cpu:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
