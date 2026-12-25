"""Profile the residual inside _lazy_a_scan on S1-A2 (#2296)."""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
COST_RUN = REPO_ROOT / "reports" / "s1-a2-lazy-a-cost" / "run.py"
spec = importlib.util.spec_from_file_location("lazy_a_cost_run", COST_RUN)
cost_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cost_mod)

fw = cost_mod.fw
load_case = cost_mod.load_case
approximate_design = cost_mod.approximate_design


def _profile_s1_a2(F: torch.Tensor) -> tuple[dict, dict, float, float]:
    parts = {k: 0.0 for k in ("a", "b_eps_a", "b_solve", "b_eps_rho", "c", "d", "e", "f", "scan_total")}
    rescans = {"keys_is_none": 0, "failed_margin": 0, "idx_gt_half_m": 0}
    cand_sizes: list[int] = []
    ctx = {"in_scan": False, "in_b": False, "m": F.shape[0], "keys_none": False, "uniq": 0, "nz": False, "idx_n": 0, "st": None, "t0": 0.0, "cause": None}

    def close(now: float) -> None:
        if ctx["st"] is not None:
            parts[ctx["st"]] += now - ctx["t0"]
            ctx["st"] = None

    orig = (fw._lazy_a_scan, torch.cholesky_inverse, fw._lazy_eps_a, torch.linalg.solve,
            fw._lazy_eps_rho, torch.unique, torch.nonzero, torch.linalg.solve_triangular, torch.searchsorted)
    o_scan, o_chol_inv, o_eps_a, o_solve, o_eps_rho, o_uniq, o_nz, o_trsm, o_ss = orig

    def w_chol_inv(*args, **kwargs):
        if ctx["in_scan"] and not ctx["in_b"] and ctx["st"] is None and not ctx["keys_none"]:
            ctx["st"], ctx["t0"] = "a", time.perf_counter()
        return o_chol_inv(*args, **kwargs)

    def w_eps_a(M, L):
        if not ctx["in_scan"]:
            return o_eps_a(M, L)
        t = time.perf_counter(); close(t); ctx["in_b"] = True
        try:
            out = o_eps_a(M, L)
        finally:
            ctx["in_b"] = False
        parts["b_eps_a"] += time.perf_counter() - t
        return out

    def w_solve(A, B):
        if not ctx["in_scan"]:
            return o_solve(A, B)
        t = time.perf_counter(); ctx["in_b"] = True
        try:
            out = o_solve(A, B)
        finally:
            ctx["in_b"] = False
        parts["b_solve"] += time.perf_counter() - t
        return out

    def w_eps_rho(M, M_prev, X, H):
        if not ctx["in_scan"]:
            return o_eps_rho(M, M_prev, X, H)
        t = time.perf_counter(); ctx["in_b"] = True
        try:
            out = o_eps_rho(M, M_prev, X, H)
        finally:
            ctx["in_b"] = False
        parts["b_eps_rho"] += time.perf_counter() - t
        return out

    def w_uniq(*args, **kwargs):
        if ctx["in_scan"] and not ctx["in_b"]:
            ctx["uniq"] += 1
        return o_uniq(*args, **kwargs)

    def w_nz(*args, **kwargs):
        if not ctx["in_scan"] or ctx["in_b"]:
            return o_nz(*args, **kwargs)
        t = time.perf_counter(); close(t); ctx["nz"], ctx["st"], ctx["t0"] = True, "d", t
        out = o_nz(*args, **kwargs); ctx["idx_n"] = int(out.numel()); return out

    def w_trsm(A, B, *args, **kwargs):
        if not ctx["in_scan"] or ctx["in_b"]:
            return o_trsm(A, B, *args, **kwargs)
        t = time.perf_counter()
        if ctx["keys_none"]:
            ctx["cause"], ctx["st"], ctx["t0"] = "keys_is_none", "f", t
        elif not ctx["nz"] and ctx["uniq"] == 0:
            ctx["cause"], ctx["st"], ctx["t0"] = "failed_margin", "f", t
        elif not ctx["nz"]:
            ctx["st"], ctx["t0"] = "c", t
            out = o_trsm(A, B, *args, **kwargs); t1 = time.perf_counter(); close(t1)
            ctx["st"], ctx["t0"] = "d", t1; return out
        elif ctx["idx_n"] > ctx["m"] // 2:
            close(t); ctx["cause"], ctx["st"], ctx["t0"] = "idx_gt_half_m", "f", t
        else:
            close(t); ctx["st"], ctx["t0"] = "e", t; cand_sizes.append(int(B.shape[0]))
        return o_trsm(A, B, *args, **kwargs)

    def w_ss(*args, **kwargs):
        if ctx["in_scan"] and not ctx["in_b"]:
            close(time.perf_counter())
        return o_ss(*args, **kwargs)

    def w_scan(F_in, L, V, support, keys, R_scale, M_prev, M, state=None):
        ctx.update(in_scan=True, in_b=False, m=F_in.shape[0], keys_none=keys is None, uniq=0, nz=False, idx_n=0, st=None, t0=0.0, cause=None)
        t_start = time.perf_counter()
        try:
            out = o_scan(F_in, L, V, support, keys, R_scale, M_prev, M, state=state)
        finally:
            t_end = time.perf_counter(); close(t_end); ctx["in_scan"] = False
        parts["scan_total"] += t_end - t_start
        if ctx["cause"] is not None:
            rescans[ctx["cause"]] += 1
        return out

    scan_calls = [0]
    fw._lazy_a_scan = lambda *a, **kw: (scan_calls.__setitem__(0, scan_calls[0] + 1) or w_scan(*a, **kw))
    torch.cholesky_inverse, fw._lazy_eps_a, torch.linalg.solve = w_chol_inv, w_eps_a, w_solve
    fw._lazy_eps_rho, torch.unique, torch.nonzero = w_eps_rho, w_uniq, w_nz
    torch.linalg.solve_triangular, torch.searchsorted = w_trsm, w_ss
    try:
        tw0, tc0 = time.perf_counter(), time.process_time()
        sol = approximate_design(F, "A", method="pairwise")
        tw, tc = time.perf_counter() - tw0, time.process_time() - tc0
    finally:
        (fw._lazy_a_scan, torch.cholesky_inverse, fw._lazy_eps_a, torch.linalg.solve,
         fw._lazy_eps_rho, torch.unique, torch.nonzero, torch.linalg.solve_triangular, torch.searchsorted) = orig

    parts["b"] = parts["b_eps_a"] + parts["b_solve"] + parts["b_eps_rho"]
    parts["other"] = parts["scan_total"] - sum(parts[k] for k in ("a", "b", "c", "d", "e", "f"))
    cand_stats = {"lazy_steps": len(cand_sizes), "min": min(cand_sizes),
                  "median": statistics.median(cand_sizes), "max": max(cand_sizes), "sum": sum(cand_sizes)}
    return sol, {"scan_calls": scan_calls[0], "parts_s": parts, "rescans": rescans, "cand": cand_stats}, tw, tc


def main() -> None:
    tw_all, tc_all = time.perf_counter(), time.process_time()
    torch.set_num_threads(1)
    check_out = cost_mod._check_s1()
    F = load_case("S1-A2")
    _ = approximate_design(F, "A", method="pairwise")  # warm-up discarded
    t0_w, t0_c = time.perf_counter(), time.process_time()
    unprof = approximate_design(F, "A", method="pairwise")
    unprof_w, unprof_c = time.perf_counter() - t0_w, time.process_time() - t0_c
    prof_sol, prof, prof_w, prof_c = _profile_s1_a2(F)
    eq = bool(torch.equal(prof_sol["weights"], unprof["weights"]))
    assert eq, "profiled and unprofiled weights differ"
    p = prof["parts_s"]
    resid = p["scan_total"] - p["b"]
    res = {
        "task": "#2296", "git_sha": cost_mod._git_sha(), "cpu_model": cost_mod._cpu_model(),
        "python": sys.version.split()[0], "torch": torch.__version__, "threads": 1,
        "cases_check": check_out, "m": int(F.shape[0]), "weights_equal": eq,
        "unprofiled_wall_s": unprof_w, "unprofiled_cpu_s": unprof_c,
        "profiled_wall_s": prof_w, "profiled_cpu_s": prof_c,
        "total_wall_s": time.perf_counter() - tw_all, "total_cpu_s": time.process_time() - tc_all,
        "iterations": int(unprof["iterations"]), "residual_equiv_s": resid,
        "p1_cef_over_resid": (p["c"] + p["e"] + p["f"]) / resid,
        "p2_median_over_m": prof["cand"]["median"] / F.shape[0],
        "p3_f_over_scan_total": p["f"] / p["scan_total"],
        **prof,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
