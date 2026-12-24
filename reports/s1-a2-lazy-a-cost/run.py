"""S1-A2 / S1-A3 lazy A certification cost profile (#2276)."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmarks.s1.cases import load_case
from torchoed import approximate_design
from torchoed.solvers import frank_wolfe as fw


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def _check_s1() -> str:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "s1" / "cases.py"), "--check"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    out = (proc.stdout + ("\n" + proc.stderr if proc.stderr.strip() else "")).strip()
    for name in ("S1-A1", "S1-A2", "S1-A3"):
        assert any(name in line and "[OK]" in line for line in out.splitlines()), (
            f"{name} not [OK]:\n{out}"
        )
    return out


def _run_uncertified(F: torch.Tensor) -> tuple[dict, float, float]:
    """Run head with margin forced to old 1e-9 (same as #2255 handoff)."""
    orig_eps_a = fw._lazy_eps_a
    orig_eps_rho = fw._lazy_eps_rho
    orig_f64_u = fw._F64_U
    orig_gamma = fw._gamma
    fw._lazy_eps_a = lambda M, L: 0.0
    fw._lazy_eps_rho = lambda N, M_prev, X, H: (1e-9, float(torch.linalg.svdvals(X)[0].square()))
    fw._F64_U = 0.0
    fw._gamma = lambda n: 0.0
    try:
        t0_w, t0_c = time.perf_counter(), time.process_time()
        sol = approximate_design(F, "A", method="pairwise")
        return sol, time.perf_counter() - t0_w, time.process_time() - t0_c
    finally:
        fw._lazy_eps_a = orig_eps_a
        fw._lazy_eps_rho = orig_eps_rho
        fw._F64_U = orig_f64_u
        fw._gamma = orig_gamma


def _run_profiled_head(F: torch.Tensor) -> tuple[dict, float, float, dict]:
    """Profile parts of _lazy_a_scan via local wrappers (no src instrumentation)."""
    prof = {
        "scan_calls": 0,
        "scan_total_s": 0.0,
        "lazy_eps_a_s": 0.0,
        "solve_s": 0.0,
        "svd_norm_upper_s": 0.0,
        "eps_rho_total_s": 0.0,
        "eps_rho_residual_s": 0.0,
        "other_scan_s": 0.0,
    }
    orig_scan = fw._lazy_a_scan
    orig_eps_a = fw._lazy_eps_a
    orig_eps_rho = fw._lazy_eps_rho
    orig_svd_upper = fw._svd_norm_upper
    orig_solve = torch.linalg.solve

    def wrap_eps_a(M, L):
        t0 = time.perf_counter()
        out = orig_eps_a(M, L)
        prof["lazy_eps_a_s"] += time.perf_counter() - t0
        return out

    def wrap_solve(A, B):
        t0 = time.perf_counter()
        out = orig_solve(A, B)
        prof["solve_s"] += time.perf_counter() - t0
        return out

    def wrap_svd_upper(X):
        t0 = time.perf_counter()
        out = orig_svd_upper(X)
        prof["svd_norm_upper_s"] += time.perf_counter() - t0
        return out

    def wrap_eps_rho(N, M_prev, X, H):
        t0 = time.perf_counter()
        svd_before = prof["svd_norm_upper_s"]
        out = orig_eps_rho(N, M_prev, X, H)
        dt = time.perf_counter() - t0
        svd_dt = prof["svd_norm_upper_s"] - svd_before
        prof["eps_rho_total_s"] += dt
        prof["eps_rho_residual_s"] += max(0.0, dt - svd_dt)
        return out

    def wrap_scan(*args, **kwargs):
        prof["scan_calls"] += 1
        t0 = time.perf_counter()
        out = orig_scan(*args, **kwargs)
        prof["scan_total_s"] += time.perf_counter() - t0
        return out

    fw._lazy_a_scan = wrap_scan
    fw._lazy_eps_a = wrap_eps_a
    fw._lazy_eps_rho = wrap_eps_rho
    fw._svd_norm_upper = wrap_svd_upper
    torch.linalg.solve = wrap_solve
    try:
        t0_w, t0_c = time.perf_counter(), time.process_time()
        sol = approximate_design(F, "A", method="pairwise")
        w_s, c_s = time.perf_counter() - t0_w, time.process_time() - t0_c
    finally:
        fw._lazy_a_scan = orig_scan
        fw._lazy_eps_a = orig_eps_a
        fw._lazy_eps_rho = orig_eps_rho
        fw._svd_norm_upper = orig_svd_upper
        torch.linalg.solve = orig_solve

    parts = (
        prof["lazy_eps_a_s"]
        + prof["solve_s"]
        + prof["svd_norm_upper_s"]
        + prof["eps_rho_residual_s"]
    )
    prof["other_scan_s"] = max(0.0, prof["scan_total_s"] - parts)
    return sol, w_s, c_s, prof


def _run_base_weights(case: str, base_sha: str) -> list[float]:
    code = f"""
import json, sys, torch
sys.path.insert(0, 'src')
sys.path.insert(0, '.')
from benchmarks.s1.cases import load_case
from torchoed import approximate_design
torch.set_num_threads(1)
F = load_case({case!r})
sol = approximate_design(F, 'A', method='pairwise')
print(json.dumps([float(x) for x in sol['weights']]))
"""
    import tempfile, shutil

    tmp = Path(tempfile.mkdtemp(prefix="torchoed_base_"))
    try:
        subprocess.check_call(
            ["git", "worktree", "add", "--detach", str(tmp), base_sha],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t0_w = time.perf_counter()
        out = subprocess.check_output([sys.executable, "-c", code], cwd=tmp, text=True)
        w_s = time.perf_counter() - t0_w
        return json.loads(out.strip().splitlines()[-1]), w_s
    finally:
        subprocess.call(
            ["git", "worktree", "remove", "--force", str(tmp)],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    base_sha = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    torch.set_num_threads(1)
    t_start_w, t_start_c = time.perf_counter(), time.process_time()
    check_out = _check_s1()
    print(f"[check]\n{check_out}", flush=True)

    # Discarded warm-up on S1-A2
    F_a2 = load_case("S1-A2")
    _ = approximate_design(F_a2, "A", method="pairwise")

    results: dict = {}
    profile_a2: dict = {}
    max_w_diff: dict = {}

    for case in ("S1-A2", "S1-A3"):
        F = load_case(case)
        if case == "S1-A2":
            sol_h, hw, hc, profile_a2 = _run_profiled_head(F)
        else:
            t0_w, t0_c = time.perf_counter(), time.process_time()
            sol_h = approximate_design(F, "A", method="pairwise")
            hw, hc = time.perf_counter() - t0_w, time.process_time() - t0_c

        sol_u, uw, uc = _run_uncertified(F)
        base_w, bw = _run_base_weights(case, base_sha)
        head_w = torch.tensor([float(x) for x in sol_h["weights"]], dtype=torch.float64)
        diff = float((head_w - torch.tensor(base_w, dtype=torch.float64)).abs().max())
        max_w_diff[case] = diff

        results[case] = {
            "base_wall_s": bw,
            "head_wall_s": hw,
            "head_cpu_s": hc,
            "uncertified_wall_s": uw,
            "uncertified_cpu_s": uc,
            "head_over_uncertified": hw / uw,
            "head_iterations": int(sol_h["iterations"]),
            "uncertified_iterations": int(sol_u["iterations"]),
            "head_efficiency_bound": float(sol_h["efficiency_bound"]),
            "max_weight_diff_vs_base": diff,
        }
        print(f"[{case}] {json.dumps(results[case])}", flush=True)

    p1 = "HIT" if results["S1-A2"]["head_over_uncertified"] <= 1.10 else "MISS"
    p2 = "HIT" if results["S1-A3"]["head_over_uncertified"] <= 1.10 else "MISS"
    p3 = "HIT" if all(v <= 1e-12 for v in max_w_diff.values()) else "MISS"

    payload = {
        "issue": 2276,
        "git_sha": _git_sha(),
        "base_sha": subprocess.check_output(["git", "rev-parse", base_sha], cwd=REPO_ROOT, text=True).strip(),
        "env": {
            "cpu_model": _cpu_model(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "num_threads": torch.get_num_threads(),
        },
        "s1_check": check_out,
        "total_wall_s": time.perf_counter() - t_start_w,
        "total_cpu_s": time.process_time() - t_start_c,
        "results": results,
        "profile_s1_a2_head": profile_a2,
        "predictions": {"P1": p1, "P2": p2, "P3": p3},
    }
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {out_path} P1={p1} P2={p2} P3={p3}", flush=True)


if __name__ == "__main__":
    main()
