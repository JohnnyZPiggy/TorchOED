"""P8 / L04 probe: screen-and-shrink (§341(c)/§351) vs full Frank-Wolfe to certified gap <= 1e-8 on S4 (#2598)."""
from __future__ import annotations

import json, os, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement

ROOT = Path(__file__).resolve().parents[2]
STAGES, REPEATS, K_BUDGET, SIGMA = (1e-1, 1e-2, 1e-4, 1e-8), 5, 10, 1.0


def dense_psi(U: torch.Tensor, w: torch.Tensor, sigma: float) -> float:
    n = U.shape[0]
    A = torch.eye(n, dtype=torch.float64) + (1.0 / (sigma * sigma)) * ((U * w) @ U.T)
    return float(torch.linalg.slogdet(0.5 * (A + A.T)).logabsdet)


def run_full(K: torch.Tensor) -> dict:
    tw0, tc0 = time.perf_counter(), time.process_time()
    res = sensor_placement(K, K_BUDGET, sigma=SIGMA, tol=1e-8)
    return {
        "wall_sec": time.perf_counter() - tw0, "cpu_sec": time.process_time() - tc0,
        "iterations": int(res["iterations"]), "value": float(res["value"]),
        "gap": float(res["gap"]), "reason": str(res.get("reason", "")), "weights": res["weights"],
    }


def run_shrink(U: torch.Tensor, K: torch.Tensor) -> dict:
    tw0, tc0 = time.perf_counter(), time.process_time()
    m = U.shape[1]
    F = torch.arange(m, dtype=torch.int64)
    stages = []
    any_fixed_one = False
    for tau in STAGES:
        ts0 = time.perf_counter()
        sp = sensor_placement(K[F][:, F], K_BUDGET, sigma=SIGMA, tol=tau)
        solve_wall = time.perf_counter() - ts0
        w_f = sp["weights"]

        tc_s = time.perf_counter()
        gb = sensor_gap_bound(U[:, F], w_f, K_BUDGET, sigma=SIGMA, screen=True)
        screen_wall = time.perf_counter() - tc_s
        fz, fo = gb["fixed_zero"], gb["fixed_one"]
        n_fz, n_fo = int(fz.sum()), int(fo.sum())
        n_f_before = int(F.numel())
        dropped, F_next = 0, F
        if n_fo > 0:
            any_fixed_one = True
        elif n_fz > 0 and (n_f_before - n_fz) > K_BUDGET:
            F_next = F[~fz]
            dropped = n_fz

        stages.append({
            "tau": tau, "n_F_in": n_f_before, "iterations": int(sp["iterations"]),
            "solve_wall_sec": solve_wall, "screen_wall_sec": screen_wall,
            "fw_gap": float(sp["gap"]), "screen_gap": float(gb["gap"]),
            "n_fixed_zero": n_fz, "n_fixed_one": n_fo, "n_dropped": dropped,
            "n_F_out": int(F_next.numel()), "reason": str(sp.get("reason", "")),
        })
        if tau != STAGES[-1]:
            F = F_next
        else:
            w_full = torch.zeros(m, dtype=torch.float64)
            w_full[F] = w_f
            F = F_next

    return {
        "wall_sec": time.perf_counter() - tw0, "cpu_sec": time.process_time() - tc0,
        "total_iterations": sum(s["iterations"] for s in stages),
        "final_n_F": int(F.numel()), "any_fixed_one": any_fixed_one,
        "final_fw_gap": stages[-1]["fw_gap"], "final_screen_gap": stages[-1]["screen_gap"],
        "stages": stages, "weights": w_full, "kept_mask": torch.isin(torch.arange(m), F),
    }


def main():
    torch.set_num_threads(1)
    t0, c0 = time.perf_counter(), time.process_time()
    g = torch.Generator().manual_seed(4043)
    G = torch.randn(50, 300, generator=g, dtype=torch.float64)
    sc = torch.logspace(0, -1, 300, dtype=torch.float64)[torch.randperm(300, generator=g)]
    U = G * sc
    K = U.T @ U

    full_runs = [run_full(K) for _ in range(REPEATS)]
    shrink_runs = [run_shrink(U, K) for _ in range(REPEATS)]

    f0, s0 = full_runs[0], shrink_runs[0]
    w_full_ref, w_shrink_ref = f0["weights"], s0["weights"]
    dropped_mask = ~s0["kept_mask"]
    max_w_dropped = float(w_full_ref[dropped_mask].max()) if bool(dropped_mask.any()) else 0.0
    o1_pass = max_w_dropped <= 1e-6

    psi_full = dense_psi(U, w_full_ref, SIGMA)
    psi_shrink = dense_psi(U, w_shrink_ref, SIGMA)
    psi_diff = abs(psi_shrink - psi_full)
    o2_pass = psi_diff <= 1e-8 * max(1.0, abs(psi_full))

    full_wall_med = statistics.median(r["wall_sec"] for r in full_runs)
    shrink_wall_med = statistics.median(r["wall_sec"] for r in shrink_runs)
    wall_ratio = shrink_wall_med / full_wall_med
    iter_ratio = s0["total_iterations"] / f0["iterations"]

    stages_med = []
    for i, st in enumerate(s0["stages"]):
        stages_med.append({
            **st,
            "solve_wall_sec": round(statistics.median(r["stages"][i]["solve_wall_sec"] for r in shrink_runs), 6),
            "screen_wall_sec": round(statistics.median(r["stages"][i]["screen_wall_sec"] for r in shrink_runs), 6),
        })

    if not (o1_pass and o2_pass):
        decision = "FAIL"
    elif wall_ratio <= 0.5:
        decision = "SHRINK-GO"
    elif wall_ratio <= 0.9:
        decision = "SHRINK-MARGINAL"
    else:
        decision = "SHRINK-NO-GO"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "torch_threads": torch.get_num_threads(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seed": 4043, "repeats": REPEATS, "stages_tol": list(STAGES),
        "full": {
            "iterations": f0["iterations"], "value": f0["value"], "gap": f0["gap"], "reason": f0["reason"],
            "psi_dense": psi_full, "wall_med_sec": round(full_wall_med, 6),
            "wall_repeats": [round(r["wall_sec"], 6) for r in full_runs],
            "cpu_sum_sec": round(sum(r["cpu_sec"] for r in full_runs), 6),
        },
        "shrink": {
            "total_iterations": s0["total_iterations"], "final_n_F": s0["final_n_F"],
            "n_dropped_total": int(dropped_mask.sum()), "any_fixed_one": s0["any_fixed_one"],
            "final_fw_gap": s0["final_fw_gap"], "final_screen_gap": s0["final_screen_gap"],
            "psi_dense": psi_shrink, "wall_med_sec": round(shrink_wall_med, 6),
            "wall_repeats": [round(r["wall_sec"], 6) for r in shrink_runs],
            "cpu_sum_sec": round(sum(r["cpu_sec"] for r in shrink_runs), 6),
            "stages": stages_med,
        },
        "ratios": {"wall_shrink_over_full": wall_ratio, "iter_shrink_over_full": iter_ratio, "psi_abs_diff": psi_diff},
        "oracles": {"O1": o1_pass, "O1_max_w_dropped_in_full": max_w_dropped, "O2": o2_pass, "O2_psi_abs_diff": psi_diff},
        "decision": decision,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} wall_ratio={wall_ratio:.4f} iter_ratio={iter_ratio:.4f} "
          f"full_wall={full_wall_med:.4f}s shrink_wall={shrink_wall_med:.4f}s final_F={s0['final_n_F']} "
          f"O1={o1_pass} (max_w={max_w_dropped:.2e}) O2={o2_pass} (dpsi={psi_diff:.2e})")


if __name__ == "__main__":
    main()
