"""P13 / L08 probe: mixing gain and surrogate gap scaling in D and K via mixed_regret_design (#2631 + A1)."""
from __future__ import annotations

import concurrent.futures, importlib.util, json, os, platform, random, subprocess, sys, time
from pathlib import Path
import numpy as np, scipy, torch
from scipy.optimize import linprog
from torchoed.criteria.decision import mixed_regret_design

ROOT = Path(__file__).resolve().parents[2]
RADII = (0.2, 0.5, 1.0)


def load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def solve_h_star(W: np.ndarray) -> float:
    D = W.shape[0]
    A_ub = np.hstack([W.T, -np.ones((D, 1), dtype=np.float64)])
    A_eq = np.zeros((1, D + 1), dtype=np.float64); A_eq[0, :D] = 1.0
    c = np.zeros(D + 1, dtype=np.float64); c[D] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(D), A_eq=A_eq, b_eq=np.array([1.0]),
                  bounds=[(0.0, 1.0)] * D + [(None, None)], method="highs")
    if res.status != 0:
        raise RuntimeError(f"HiGHS H* failed: {res.message}")
    return float(res.fun)


def grid_g_k3(weights: torch.Tensor, liks: list[torch.Tensor], loss: torch.Tensor, costs: torch.Tensor,
              prior: torch.Tensor, eps: float, grid: torch.Tensor) -> float:
    tv = 0.5 * (grid - prior[None, :]).abs().sum(dim=1)
    pts = torch.cat([grid[tv <= eps + 1e-12], prior[None, :]], dim=0)
    fs = torch.stack([(loss[None, :, :, None] * pts[:, None, :, None] * L[None, None, :, :]).sum(dim=2).amin(dim=1).sum(dim=1) + c
                      for L, c in zip(liks, costs)], dim=1)
    return float(((fs @ weights) - fs.amin(dim=1)).max().item())


def gen_instance(rand_instance, rand_lik, rng: random.Random, K: int, D: int):
    L, p, P1, P2, c1, c2 = rand_instance(rng, K)
    Ps, cs = [P1, P2], [c1, c2]
    for _ in range(3, D + 1):
        Ps.append(rand_lik(rng, K, rng.choice((1, 2, 3))))
        cs.append(rng.randint(0, 10) / 100.0)
    return L, p, Ps, cs


_W_MODS: dict = {}


def _init_worker():
    torch.set_num_threads(1)
    ms = load_mod("ms_probe", "reports/p13-l08-multistate-rankings/probe.py")
    t353 = load_mod("t353", "tests/test_mixed_regret_353.py")
    _W_MODS["rand_instance"], _W_MODS["rand_lik"], _W_MODS["scipy_pw"] = ms.rand_instance, ms.rand_lik, t353._scipy_pairwise
    _W_MODS["grid200"] = torch.tensor(
        [[i / 200, j / 200, (200 - i - j) / 200] for i in range(201) for j in range(201 - i)], dtype=torch.float64
    )


def _run_cell_inst(args: tuple[int, int, int, bool]) -> dict:
    K, D, i, do_o3 = args
    wc0 = time.process_time()
    seed = 37000 + 1000 * K + 100 * D + i
    L, p, Ps, cs = gen_instance(_W_MODS["rand_instance"], _W_MODS["rand_lik"], random.Random(seed), K, D)
    p_t, L_t = torch.tensor(p, dtype=torch.float64), torch.tensor(L, dtype=torch.float64)
    Ps_t, c_t = [torch.tensor(P, dtype=torch.float64) for P in Ps], torch.tensor(cs, dtype=torch.float64)
    recs, ceil_exc, low_p, o3_part = [], [], [], []
    o1_max, o1_n = 0.0, 0
    for eps in RADII:
        ts = time.perf_counter()
        res = mixed_regret_design(p_t, Ps_t, -L_t, radius=eps, cost=c_t, tol=1e-10, max_iter=50)
        dt = time.perf_counter() - ts
        U, lo = float(res["upper"]), float(res["lower"])
        W = res["pairwise"].detach().cpu().numpy()
        p_vec, P_est, H_star = W.max(axis=1), float(res["pure_regret"].min()), solve_h_star(W)
        elig = P_est > 1e-9
        if elig:
            g_val, g_lo = (P_est - U) / P_est, (P_est - lo) / P_est
            s_val = (H_star - U) / H_star if H_star > 1e-12 else 0.0
            s_lo = (H_star - lo) / H_star if H_star > 1e-12 else 0.0
            p_pos = [float(x) for x in p_vec]
            P_w = min(p_pos)
            ceil_g = 1.0 - (1.0 / sum(1.0 / x for x in p_pos)) / P_w if P_w > 0.0 else 0.0
            if g_val - ceil_g > 1e-8:
                ceil_exc.append({"K": K, "D": D, "seed": seed, "eps": eps, "g": g_val, "ceil_g": ceil_g, "diff": g_val - ceil_g, "P": P_est})
            if P_est < 1e-6:
                low_p.append({"K": K, "D": D, "seed": seed, "eps": eps, "P": P_est, "U": U, "L": lo, "g": g_val, "ceil_g": ceil_g})
        else:
            g_val = g_lo = s_val = s_lo = ceil_g = 0.0
        if D == 2:
            a = _W_MODS["scipy_pw"](p_t, Ps_t[0], Ps_t[1], L_t, eps, cs[0], cs[1], linprog)
            b = _W_MODS["scipy_pw"](p_t, Ps_t[1], Ps_t[0], L_t, eps, cs[1], cs[0], linprog)
            cf = 0.0 if (a <= 0.0 or b <= 0.0) else (a * b) / (a + b)
            o1_max, o1_n = max(o1_max, abs(U - cf)), o1_n + 1
        if do_o3:
            gg = grid_g_k3(res["weights"], Ps_t, L_t, c_t, p_t, eps, _W_MODS["grid200"])
            diff = U - gg
            o3_part.append({"seed": seed, "eps": eps, "U": U, "G_grid": gg, "diff": diff, "ok": (-1e-12 <= diff <= 2e-2)})
        recs.append({"eligible": elig, "g": g_val, "g_from_L": g_lo, "s": s_val, "s_from_L": s_lo,
                     "ceil_g": ceil_g, "gap": U - lo, "iters": int(res["iterations"]), "wall_s": dt})
    return {"recs": recs, "ceil_exc": ceil_exc, "low_p": low_p, "o1_max": o1_max, "o1_n": o1_n,
            "o3_part": o3_part, "cpu_s": time.process_time() - wc0}


def _run_o2_inst(args: tuple[int, dict]) -> dict:
    i, w_refs = args
    wc0 = time.process_time()
    seed = 36000 + i
    L, p, Ps, cs = gen_instance(_W_MODS["rand_instance"], _W_MODS["rand_lik"], random.Random(seed), 3, 3)
    p_t, L_t = torch.tensor(p, dtype=torch.float64), torch.tensor(L, dtype=torch.float64)
    Ps_t, c_t = [torch.tensor(P, dtype=torch.float64) for P in Ps], torch.tensor(cs, dtype=torch.float64)
    max_dev, h_strict = 0.0, 0
    for j in range(11):
        eps = j / 10.0
        res = mixed_regret_design(p_t, Ps_t, -L_t, radius=eps, cost=c_t, tol=1e-10, max_iter=50)
        W = res["pairwise"].detach().cpu().numpy()
        max_dev = max(max_dev, float(np.max(np.abs(W - w_refs[round(eps, 4)]))))
        h_strict += int(solve_h_star(W) - float(res["upper"]) > 1e-9)
    return {"max_dev": max_dev, "h_strict": h_strict, "n": 11, "cpu_s": time.process_time() - wc0}


def summarize_cell(recs: list[dict]) -> dict:
    elig = [r for r in recs if r["eligible"]]
    gs, ss, ceils = [r["g"] for r in elig], [r["s"] for r in elig], [r["ceil_g"] for r in elig]
    closed = [r for r in recs if r["gap"] <= 1e-8]
    its, ws = [r["iters"] for r in recs], [r["wall_s"] for r in recs]
    n_mat_g, n_mat_s = sum(1 for x in gs if x >= 0.05), sum(1 for x in ss if x >= 0.05)
    n_mat_g_hi = sum(1 for r in elig if (r["g_from_L"] >= 0.05 if r["gap"] > 1e-8 else r["g"] >= 0.05))
    n_mat_s_hi = sum(1 for r in elig if (r["s_from_L"] >= 0.05 if r["gap"] > 1e-8 else r["s"] >= 0.05))
    return {
        "n_pairs": len(recs), "n_eligible": len(elig), "n_open": len(recs) - len(closed),
        "closed_frac": len(closed) / len(recs) if recs else 0.0,
        "g_mat_count": n_mat_g, "g_mat_frac": n_mat_g / len(elig) if elig else 0.0,
        "g_mat_frac_hi_if_open": n_mat_g_hi / len(elig) if elig else 0.0,
        "g_median": float(np.median(gs)) if gs else 0.0, "g_max": float(max(gs)) if gs else 0.0,
        "s_mat_count": n_mat_s, "s_mat_frac": n_mat_s / len(elig) if elig else 0.0,
        "s_mat_frac_hi_if_open": n_mat_s_hi / len(elig) if elig else 0.0,
        "s_median": float(np.median(ss)) if ss else 0.0, "s_max": float(max(ss)) if ss else 0.0,
        "ceil_median": float(np.median(ceils)) if ceils else 0.0, "ceil_max": float(max(ceils)) if ceils else 0.0,
        "ceil_lt_005_count": sum(1 for c in ceils if c < 0.05),
        "iters_median": float(np.median(its)) if its else 0.0, "iters_max": int(max(its)) if its else 0,
        "max_open_gap": float(max(r["gap"] for r in recs)) if recs else 0.0,
        "wall_median_s": float(np.median(ws)) if ws else 0.0, "wall_max_s": float(max(ws)) if ws else 0.0,
    }


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    n_workers = min(8, os.cpu_count() or 1)
    cells, all_recs = {}, []
    o1_max_dev, o1_n, worker_cpu = 0.0, 0, 0.0
    o3_rows, ceil_exceed, low_p_rows = [], [], []

    ref2604 = json.loads((ROOT / "reports/p13-l08-mixed-regret/results.json").read_text(encoding="utf-8"))
    w_by_seed: dict[int, dict[float, np.ndarray]] = {}
    for r in ref2604["extension_3design"]["W_matrices"]:
        w_by_seed.setdefault(r["seed"], {})[round(r["eps"], 4)] = np.array(r["W"], dtype=np.float64)

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        for K in (3, 4):
            n_inst = 20 if K == 3 else 10  # Authorized budget fallback: K=4 reduced to 10 instances (i=0..9)
            for D in (2, 3, 4, 5):
                tasks = [(K, D, i, K == 3 and D == 3 and i < 7) for i in range(n_inst)]
                recs = []
                for out_i in pool.map(_run_cell_inst, tasks):
                    recs.extend(out_i["recs"]); all_recs.extend(out_i["recs"])
                    ceil_exceed.extend(out_i["ceil_exc"]); low_p_rows.extend(out_i["low_p"])
                    o1_max_dev = max(o1_max_dev, out_i["o1_max"]); o1_n += out_i["o1_n"]
                    o3_rows.extend(out_i["o3_part"]); worker_cpu += out_i["cpu_s"]
                cells[f"K{K}_D{D}"] = summarize_cell(recs)
                print(f"Cell K{K}_D{D}: n={len(recs)} elig={cells[f'K{K}_D{D}']['n_eligible']} open={cells[f'K{K}_D{D}']['n_open']} wall={time.perf_counter()-t0:.1f}s", flush=True)
        o3_rows = o3_rows[:20]
        o2_max_w_dev, o2_h_strict, o2_n = 0.0, 0, 0
        for out_o2 in pool.map(_run_o2_inst, [(i, w_by_seed[36000 + i]) for i in range(50)]):
            o2_max_w_dev = max(o2_max_w_dev, out_o2["max_dev"])
            o2_h_strict += out_o2["h_strict"]; o2_n += out_o2["n"]; worker_cpu += out_o2["cpu_s"]
        print(f"O2 done: n={o2_n} max_w_dev={o2_max_w_dev:.2e} h_strict={o2_h_strict} wall={time.perf_counter()-t0:.1f}s", flush=True)

    o1_ok, o2_ok = o1_max_dev <= 1e-8, o2_max_w_dev <= 1e-8
    o3_ok = len(o3_rows) == 20 and all(r["ok"] for r in o3_rows)
    bracket_flag = "BRACKET-CLOSES" if all(c["closed_frac"] >= 0.95 for c in cells.values()) else "BRACKET-OPEN"
    grows_pt = all(cells[f"K{K}_D5"]["g_mat_frac"] >= cells[f"K{K}_D2"]["g_mat_frac"] + 0.10 for K in (3, 4))
    grows_hi = all(cells[f"K{K}_D5"]["g_mat_frac_hi_if_open"] >= cells[f"K{K}_D2"]["g_mat_frac"] + 0.10 for K in (3, 4))
    grows_lo = all(cells[f"K{K}_D5"]["g_mat_frac"] >= cells[f"K{K}_D2"]["g_mat_frac_hi_if_open"] + 0.10 for K in (3, 4))
    mixing_flag = "UNRESOLVED" if (grows_hi != grows_lo or ceil_exceed) else ("MIXING-GROWS" if grows_pt else "MIXING-FLAT")
    surr_pt = any(cells[f"K{K}_D{D}"]["s_mat_frac"] >= 0.10 for K in (3, 4) for D in (4, 5))
    surr_hi = any(cells[f"K{K}_D{D}"]["s_mat_frac_hi_if_open"] >= 0.10 for K in (3, 4) for D in (4, 5))
    surr_flag = "UNRESOLVED" if (surr_pt != surr_hi or ceil_exceed) else ("SURROGATE-MATTERS" if surr_pt else "SURROGATE-ADEQUATE")

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = {
        "git_sha": sha,
        "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
                 "torch": torch.__version__, "scipy": scipy.__version__, "workers": n_workers},
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round((time.process_time() - c0) + worker_cpu, 4),
        "seeds": {"main_cells": "37000 + 1000*K + 100*D + i (K=3: i=0..19; K=4: i=0..9 budget fallback)", "o2_reconciliation": "36000..36049"},
        "cells": cells, "overall": summarize_cell(all_recs),
        "a1_checks": {"ceil_exceed_count": len(ceil_exceed), "ceil_exceed": ceil_exceed,
                      "low_p_count": len(low_p_rows), "low_p_rows": low_p_rows},
        "oracles": {
            "O1": {"pass": o1_ok, "n_pairs": o1_n, "max_dev": o1_max_dev},
            "O2": {"pass": o2_ok, "n_pairs": o2_n, "max_w_dev": o2_max_w_dev,
                   "h_strict_gt_1e9": o2_h_strict, "ref_2604_h_strict": int(ref2604["extension_3design"]["overall"]["n_h_strict"])},
            "O3": {"pass": o3_ok, "n_pairs": len(o3_rows),
                   "min_diff": min(r["diff"] for r in o3_rows), "max_diff": max(r["diff"] for r in o3_rows)},
        },
        "flags": {"mixing": mixing_flag, "surrogate": surr_flag, "bracket": bracket_flag},
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done flags={out['flags']} O1={o1_ok}({o1_max_dev:.2e}) O2={o2_ok}({o2_max_w_dev:.2e}, h_strict={o2_h_strict}) "
          f"O3={o3_ok} ceil_exc={len(ceil_exceed)} low_p={len(low_p_rows)} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
