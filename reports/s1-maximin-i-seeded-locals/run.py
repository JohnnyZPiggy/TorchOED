"""Same-host S1-M1/M2 maximin I before/after seeded wider active-set locals (#2333)."""
from __future__ import annotations

import importlib.util, json, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from benchmarks.s1.cases import load_case
import torchoed.solvers.maximin as mm
from torchoed import maximin_design

_spec = importlib.util.spec_from_file_location("prev_run", REPO / "reports/s1-maximin-i-active-locals/run.py")
_prev = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_prev)

def _base_locals(F, criterion, B, tol, max_iter, *, return_support: bool = False):
    """Exact PR #2330 active-set I branch for same-host base comparison."""
    local, bounds, supp, w_prev = [], [], [], None
    for j in range(F.shape[0]):
        X, result = F[j], None
        if criterion == "I" and w_prev is not None and X.shape[0] > mm._ACTIVE_I_MIN_M:
            S = torch.nonzero(w_prev > 0).flatten()
            for _ in range(4):
                r = mm.approximate_design(X[S], "I", B=B[j], tol=tol, max_iter=max_iter)
                w = X.new_zeros(X.shape[0]).index_copy_(0, S, r["weights"])
                full = mm.approximate_design(X, "I", B=B[j], tol=tol, max_iter=0, initial_weights=w)
                if full["efficiency_bound"] >= 1.0 - tol:
                    result = full; break
                M = mm.weighted_information(X[S], r["weights"])
                Z = X @ torch.cholesky_inverse(torch.linalg.cholesky(M))
                d = ((Z @ B[j]) * Z).sum(1); d[S] = float("-inf")
                k_add = min(max(S.numel(), 64), X.shape[0] - S.numel())
                if k_add == 0: break
                S = torch.cat([S, torch.topk(d, k_add).indices])
        if result is None:
            result = mm.approximate_design(X, criterion, B=B[j], tol=tol, max_iter=max_iter)
        Q = mm.weighted_information(X, result["weights"], max_elements=max(1_000_000, X.numel()))
        local.append(-mm.i_optimality(Q, B[j])); w_prev = result["weights"]; bounds.append(result["efficiency_bound"])
        if return_support: supp.append(torch.nonzero(result["weights"] > 1e-9).flatten())
    out = (torch.stack(local).to(F.device), F.new_tensor(bounds))
    return (*out, torch.cat(supp).unique().to(F.device) if supp else F.new_empty((0,), dtype=torch.long)) if return_support else out

def _run_one(name: str, F: torch.Tensor, B: torch.Tensor, mode: str) -> dict:
    orig_loc, orig_ad = mm._maximin_locals, mm.approximate_design
    target_loc = orig_loc if mode == "head" else _base_locals
    locals_s, cold_fb, in_loc, cur_r, rpj, sizes = 0.0, 0, False, 0, [], []
    def spy_locals(*a, **kw):
        nonlocal locals_s, in_loc
        t0, in_loc = time.perf_counter(), True
        try: return target_loc(*a, **kw)
        finally: in_loc = False; locals_s += time.perf_counter() - t0
    def spy_ad(X, *a, **kw):
        nonlocal cold_fb, cur_r
        max_it = kw.get("max_iter", a[4] if len(a) > 4 else 100_000)
        if in_loc:
            if X.shape[0] < F.shape[1]: sizes.append(int(X.shape[0])); cur_r += 1
            elif max_it > 0: cold_fb += int(cur_r > 0); rpj.append(cur_r); cur_r = 0
        res_ad = orig_ad(X, *a, **kw)
        if in_loc and X.shape[0] == F.shape[1] and max_it == 0 and res_ad["efficiency_bound"] >= 1.0 - kw.get("tol", 1e-9):
            rpj.append(cur_r); cur_r = 0
        return res_ad
    mm._maximin_locals, mm.approximate_design = spy_locals, spy_ad
    try:
        tw0, tc0 = time.perf_counter(), time.process_time()
        res = maximin_design(F, "I", B=B, method="interior", screen=True)
        wall_s, cpu_s = time.perf_counter() - tw0, time.process_time() - tc0
    finally: mm._maximin_locals, mm.approximate_design = orig_loc, orig_ad
    rj1 = rpj[1:]
    return {
        "case": name, "mode": mode, "wall_s": wall_s, "cpu_s": cpu_s, "locals_s": locals_s,
        "rounds_per_scenario": rpj, "mean_rounds_j_ge_1": statistics.fmean(rj1) if rj1 else 0.0,
        "sub_size_min": min(sizes) if sizes else 0, "sub_size_median": float(statistics.median(sizes)) if sizes else 0.0,
        "sub_size_max": max(sizes) if sizes else 0, "sub_calls": len(sizes), "cold_fallbacks": cold_fb,
        "iterations": int(res["iterations"]), "reason": str(res["reason"]),
        "ratio_bound_certified": float(res["ratio_bound_certified"]), "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
    }

def main() -> None:
    torch.set_num_threads(1)
    t0_w, t0_c = time.perf_counter(), time.process_time()
    chk = subprocess.run([sys.executable, str(REPO / "benchmarks/s1/cases.py"), "--check"], cwd=REPO, capture_output=True, text=True)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    F1, F2 = load_case("S1-M1"), load_case("S1-M2")
    B1, B2 = _prev._make_B(F1.shape[0]), _prev._make_B(F2.shape[0])
    _ = maximin_design(F1, "I", B=B1, method="interior", screen=True)
    runs = {c: {"base": _run_one(c, F, B, "base"), "head": _run_one(c, F, B, "head")} for c, F, B in (("S1-M1", F1, B1), ("S1-M2", F2, B2))}
    m1b, m1h, m2b, m2h = runs["S1-M1"]["base"], runs["S1-M1"]["head"], runs["S1-M2"]["base"], runs["S1-M2"]["head"]
    loc_ratio, wall_ratio = m2h["locals_s"] / m2b["locals_s"], m2h["wall_s"] / m2b["wall_s"]
    preds = {
        "P1_m2_locals_ratio_le_0.7": loc_ratio <= 0.7,
        "P2_m2_mean_rounds_j_ge_1_le_2.0": m2h["mean_rounds_j_ge_1"] <= 2.0,
        "P3_certified_and_ratio_preserved": (
            m1h["reason"] == "certified" and m2h["reason"] == "certified"
            and m1h["ratio_bound_certified"] >= m1b["ratio_bound_certified"] - 1e-9
            and m2h["ratio_bound_certified"] >= m2b["ratio_bound_certified"] - 1e-9
        ),
        "P4_m2_outer_iters_le_base": m2h["iterations"] <= m2b["iterations"],
    }
    out = {
        "issue": 2333, "git_sha": git_sha, "cpu_model": platform.processor() or "unknown",
        "python": sys.version.split()[0], "torch": torch.__version__, "threads": 1,
        "command": f"{sys.executable} reports/s1-maximin-i-seeded-locals/run.py",
        "cases_check_exit": chk.returncode, "cases_check": (chk.stdout + chk.stderr).strip(),
        "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
        "ratios": {"S1-M2_locals_head_over_base": loc_ratio, "S1-M2_wall_head_over_base": wall_ratio},
        "predictions": preds, "runs": runs,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"M2 locals={loc_ratio:.3f} wall={wall_ratio:.3f} mean_rounds={m2h['mean_rounds_j_ge_1']:.3f} preds={preds} wall_tot={out['total_wall_s']:.2f}s")

if __name__ == "__main__":
    main()
