"""P13 / L08 probe: §353 common-prior mixed-design regret on frozen K = 3 instances (#2600 + A1)."""
from __future__ import annotations

import importlib.util, json, platform, random, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import linprog
import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ms_probe", ROOT / "reports/p13-l08-multistate-rankings/probe.py")
_ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ms)
rand_instance, rand_lik, rule_vectors = _ms.rand_instance, _ms.rand_lik, _ms.rule_vectors
RADII = [j / 10.0 for j in range(11)]


def nondominated(R: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    keep = [i for i in range(len(R)) if not any(
        np.all(R[j] <= R[i] + tol) and (np.any(R[j] < R[i] - tol) or j < i) for j in range(len(R)) if j != i)]
    return R[keep]


def build_oracle_lp(R_list: list[np.ndarray], p: np.ndarray):
    K, D = len(p), len(R_list)
    nv, nr = 2 * K + D, sum(len(R) for R in R_list)
    A_ub, b_ub = np.zeros((2 * K + 1 + nr, nv)), np.zeros(2 * K + 1 + nr)
    for k in range(K):
        A_ub[k, k], A_ub[k, K + D + k], b_ub[k] = 1.0, -1.0, p[k]
        A_ub[K + k, k], A_ub[K + k, K + D + k], b_ub[K + k] = -1.0, -1.0, -p[k]
    A_ub[2 * K, K + D :] = 1.0
    row = 2 * K + 1
    for d, R in enumerate(R_list):
        m = len(R)
        A_ub[row : row + m, :K], A_ub[row : row + m, K + d] = -R, 1.0
        row += m
    A_eq = np.zeros((1, nv))
    A_eq[0, :K] = 1.0
    return A_ub, b_ub, A_eq, np.array([1.0]), [(0.0, 1.0)] * K + [(None, None)] * D + [(0.0, None)] * K


def f_vals(R_list: list[np.ndarray], costs: np.ndarray, pi: np.ndarray) -> np.ndarray:
    return np.array([float((R @ pi).min()) + float(c) for R, c in zip(R_list, costs)])


def oracle(xi: np.ndarray, R_list: list[np.ndarray], costs: np.ndarray, lp_data, eps: float):
    A_ub, b_ub0, A_eq, b_eq, bnds = lp_data
    K, D = len(R_list[0][0]), len(R_list)
    b_ub = b_ub0.copy()
    b_ub[2 * K] = 2.0 * eps
    c_const, c_base = float(xi @ costs), np.zeros(2 * K + D)
    c_base[K : K + D] = -xi
    best_v, best_pi, best_e, non_opt = -float("inf"), None, 0, 0
    w_row, all_ej = np.zeros(D), []
    for e, Re in enumerate(R_list):
        best_e_v = -float("inf")
        for a_ej in Re:
            c_obj = c_base.copy()
            c_obj[:K] = a_ej
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")
            if res.status != 0:
                non_opt += 1
                continue
            val, pi = float(-res.fun) + c_const - float(costs[e]), res.x[:K]
            all_ej.append((val, pi, e))
            if val > best_e_v:
                best_e_v = val
            if val > best_v:
                best_v, best_pi, best_e = val, pi, e
        w_row[e] = best_e_v
    return best_v, best_pi, best_e, w_row, all_ej, non_opt


def solve_master(W_rows: list[np.ndarray], D: int):
    m = len(W_rows)
    A_ub = np.hstack([np.array(W_rows, dtype=np.float64), -np.ones((m, 1))])
    A_eq, c = np.zeros((1, D + 1)), np.zeros(D + 1)
    A_eq[0, :D], c[D] = 1.0, 1.0
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(m), A_eq=A_eq, b_eq=np.array([1.0]),
                  bounds=[(0.0, 1.0)] * D + [(None, None)], method="highs")
    return float(res.fun), res.x[:D], int(res.status != 0)


def solve_pair(R_list: list[np.ndarray], costs: np.ndarray, lp_data, eps: float, cap: int = 50):
    D = len(R_list)
    non_opt, o3_viol, max_lu_gap = 0, 0, 0.0
    W_mat, pure_ej = np.zeros((D, D)), []
    for d in range(D):
        e_d = np.zeros(D)
        e_d[d] = 1.0
        _, _, _, w_row, all_ej, no = oracle(e_d, R_list, costs, lp_data, eps)
        non_opt += no
        W_mat[d], W_mat[d, d] = w_row, 0.0
        pure_ej.append(all_ej)
    g_pure_vec = W_mat.max(axis=1)
    d_star = int(np.argmin(g_pure_vec))
    g_pure = float(g_pure_vec[d_star])
    h_star, _, no_h = solve_master([W_mat[:, e] for e in range(D)], D)
    non_opt += no_h

    act_vecs = [f_vals(R_list, costs, pi) - f_vals(R_list, costs, pi)[e]
                for val, pi, e in pure_ej[d_star] if val >= g_pure - 1e-10]
    if g_pure <= 1e-10 or not act_vecs:
        nomix_pred = True
    else:
        M, Wa = np.array(act_vecs, dtype=np.float64), len(act_vecs)
        A_ub = np.hstack([-M.T, np.ones((D, 1))])
        A_eq, c = np.zeros((1, Wa + 1)), np.zeros(Wa + 1)
        A_eq[0, :Wa], c[Wa] = 1.0, -1.0
        r_nm = linprog(c, A_ub=A_ub, b_ub=np.zeros(D), A_eq=A_eq, b_eq=np.array([1.0]),
                       bounds=[(0.0, 1.0)] * Wa + [(None, None)], method="highs")
        non_opt += int(r_nm.status != 0)
        nomix_pred = float(-r_nm.fun) >= g_pure - 1e-9

    xi = np.full(D, 1.0 / D)
    xi_best, L, U, S_rows, iters = xi.copy(), 0.0, float("inf"), [], 0
    for it in range(1, cap + 1):
        iters = it
        val, pi, e, _, _, no = oracle(xi, R_list, costs, lp_data, eps)
        non_opt += no
        if val < U:
            U, xi_best = val, xi.copy()
        max_lu_gap, o3_viol = max(max_lu_gap, L - U), o3_viol + int(L > U + 1e-12)
        if U - L <= 1e-10:
            break
        fv = f_vals(R_list, costs, pi)
        S_rows.append(fv - fv[e])
        L, xi, no_m = solve_master(S_rows, D)
        non_opt += no_m
        max_lu_gap, o3_viol = max(max_lu_gap, L - U), o3_viol + int(L > U + 1e-12)
        if U - L <= 1e-10:
            break
    return {
        "g_pure": g_pure, "g_star": U, "h_star": h_star, "xi_star": xi_best, "W": W_mat, "iters": iters,
        "cap_hit": int(U - L > 1e-10), "nomix_pred": nomix_pred, "non_opt": non_opt, "o3_viol": o3_viol, "max_lu_gap": max_lu_gap,
    }


def grid_eval_g(xi: np.ndarray, R_list: list[np.ndarray], costs: np.ndarray, p: np.ndarray, eps: float, grid: np.ndarray) -> float:
    tv = 0.5 * np.abs(grid - p[None, :]).sum(axis=1)
    pts = np.vstack([grid[tv <= eps + 1e-12], p[None, :]])
    F = np.stack([(pts @ R.T).min(axis=1) + c for R, c in zip(R_list, costs)], axis=1)
    return float((F @ xi - F.min(axis=1)).max())


def run_o1() -> dict:
    L, p, costs = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0.5, 0.5]), np.zeros(3)
    Ps = [np.array([[1/2, 1/2], [0.0, 1.0]]), np.array([[5/6, 1/6], [1/6, 5/6]]), np.array([[1.0, 0.0], [1/2, 1/2]])]
    R_list = [nondominated(rule_vectors(L, P)) for P in Ps]
    res = solve_pair(R_list, costs, build_oracle_lp(R_list, p), 0.5)
    verts = [Fraction(0), Fraction(1, 6), Fraction(1, 3), Fraction(2, 3), Fraction(5, 6), Fraction(1)]
    g_frac = max(
        (min(pv / 2, 1 - pv) + min(pv, Fraction(1, 6), 1 - pv) + min(pv, (1 - pv) / 2)) / 3
        - min(min(pv / 2, 1 - pv), min(pv, Fraction(1, 6), 1 - pv), min(pv, (1 - pv) / 2))
        for pv in verts
    )
    ge, he, xe = abs(res["g_star"] - 1/18), abs(res["h_star"] - 1/12), float(np.max(np.abs(res["xi_star"] - 1/3)))
    ok = ge <= 1e-12 and he <= 1e-12 and xe <= 1e-8 and g_frac == Fraction(1, 18) and res["non_opt"] == 0
    return {"pass": ok, "g_star": res["g_star"], "h_star": res["h_star"], "xi_star": [float(x) for x in res["xi_star"]],
            "g_err": ge, "h_err": he, "xi_err": xe, "exact_fraction": str(g_frac), "iters": res["iters"]}


def summarize(recs: list[dict]) -> dict:
    pos = [r for r in recs if r["g_pure"] > 1e-9]
    gs = [(r["g_pure"] - r["g_star"]) / r["g_pure"] for r in pos]
    hs = [(r["h_star"] - r["g_star"]) / r["h_star"] for r in recs if r["h_star"] > 1e-9]
    n_mat = sum(int(g >= 0.05) for g in gs)
    agree = sum(int(r["nomix_pred"] == (r["g_pure"] <= 1e-9 or (r["g_pure"] - r["g_star"]) / r["g_pure"] <= 1e-9)) for r in recs)
    its = [r["iters"] for r in recs]
    return {
        "n_pairs": len(recs), "n_pos": len(pos), "n_g_ge_005": n_mat,
        "frac_g_ge_005": n_mat / len(pos) if pos else 0.0, "frac_g_ge_005_all": n_mat / len(recs) if recs else 0.0,
        "median_g": float(np.median(gs)) if gs else 0.0, "max_g": float(max(gs)) if gs else 0.0,
        "median_h_gain": float(np.median(hs)) if hs else 0.0, "max_h_gain": float(max(hs)) if hs else 0.0,
        "n_h_strict": sum(int(r["h_star"] - r["g_star"] > 1e-9) for r in recs),
        "frac_nomix_pred": sum(int(r["nomix_pred"]) for r in recs) / len(recs) if recs else 0.0,
        "nomix_agree_frac": agree / len(recs) if recs else 0.0, "nomix_disagree": len(recs) - agree,
        "iters_median": float(np.median(its)) if its else 0.0, "iters_max": int(max(its)) if its else 0,
        "cap_hits": sum(r["cap_hit"] for r in recs),
    }


def run_suite(n_inst: int, seed_base: int, three_design: bool, grid: np.ndarray | None = None):
    all_recs, by_eps = [], {e: [] for e in RADII}
    o2_rows, w3_rows, non_opt, o3_viol, max_lu_gap, pair_idx = [], [], 0, 0, 0.0, 0
    o4_max_dev, o4_viol, mat_seeds = 0.0, 0, set()
    for i in range(n_inst):
        rng = random.Random(seed_base + i)
        L, p, P1, P2, c1, c2 = rand_instance(rng, 3)
        Ps, cs = [P1, P2], [c1, c2]
        if three_design:
            Ps.append(rand_lik(rng, 3, rng.choice((1, 2, 3))))
            cs.append(rng.randint(0, 10) / 100.0)
        R_list, costs = [nondominated(rule_vectors(L, P)) for P in Ps], np.array(cs, dtype=np.float64)
        lp_data = build_oracle_lp(R_list, p)
        for eps in RADII:
            r = solve_pair(R_list, costs, lp_data, eps)
            non_opt, o3_viol, max_lu_gap = non_opt + r["non_opt"], o3_viol + r["o3_viol"], max(max_lu_gap, r["max_lu_gap"])
            if not three_design:
                a, b = float(r["W"][0, 1]), float(r["W"][1, 0])
                g_cf, gp_cf = (a * b / (a + b), min(a, b)) if (a > 0.0 and b > 0.0) else (0.0, 0.0)
                for val, ref in ((r["g_star"], g_cf), (r["h_star"], g_cf), (r["g_pure"], gp_cf)):
                    dev = abs(val - ref)
                    o4_max_dev = max(o4_max_dev, dev)
                    o4_viol += int(dev > 1e-9 * max(1.0, abs(ref)))
            else:
                w3_rows.append({"seed": seed_base + i, "eps": eps, "W": [[round(float(x), 12) for x in row] for row in r["W"]]})
            if grid is not None and pair_idx < 20:
                gv = grid_eval_g(r["xi_star"], R_list, costs, p, eps, grid)
                diff = r["g_star"] - gv
                o2_rows.append({"idx": pair_idx, "inst": i, "eps": eps, "lp": r["g_star"], "grid": gv, "diff": diff,
                                "ok": (-1e-12 <= diff) and (diff <= 1e-2 * max(1.0, r["g_star"]))})
            if r["g_pure"] > 1e-9 and (r["g_pure"] - r["g_star"]) / r["g_pure"] >= 0.05:
                mat_seeds.add(seed_base + i)
            pair_idx += 1
            rec = {k: r[k] for k in ("g_pure", "g_star", "h_star", "iters", "cap_hit", "nomix_pred")}
            all_recs.append(rec)
            by_eps[eps].append(rec)
    ov = summarize(all_recs)
    ov["n_material_seeds"], ov["n_seeds"] = len(mat_seeds), n_inst
    return {"overall": ov, "by_eps": {f"{e:.1f}": summarize(by_eps[e]) for e in RADII}, "non_opt": non_opt,
            "o3_viol": o3_viol, "max_lu_gap": max_lu_gap, "o2_rows": o2_rows, "o4_max_dev": o4_max_dev,
            "o4_viol": o4_viol, "w3_rows": w3_rows}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    o1 = run_o1()
    grid = np.array([[i / 400, j / 400, (400 - i - j) / 400] for i in range(401) for j in range(401 - i)])
    s2 = run_suite(150, 34400, False, grid)
    s3 = run_suite(50, 36000, True, None)
    o2 = {"pass": all(r["ok"] for r in s2["o2_rows"]) and len(s2["o2_rows"]) == 20, "n": len(s2["o2_rows"]),
          "min_diff": min(r["diff"] for r in s2["o2_rows"]),
          "max_rel_diff": max(r["diff"] / max(1.0, r["lp"]) for r in s2["o2_rows"]), "rows": s2["o2_rows"]}
    o3 = {"pass": (s2["o3_viol"] + s3["o3_viol"] == 0 and s2["non_opt"] + s3["non_opt"] == 0),
          "lu_violations": s2["o3_viol"] + s3["o3_viol"], "max_lu_gap": max(s2["max_lu_gap"], s3["max_lu_gap"]),
          "non_opt": s2["non_opt"] + s3["non_opt"], "cap_hits": s2["overall"]["cap_hits"] + s3["overall"]["cap_hits"]}
    o4 = {"pass": s2["o4_viol"] == 0, "violations": s2["o4_viol"], "max_dev": s2["o4_max_dev"]}
    ok = o1["pass"] and o2["pass"] and o3["pass"] and o4["pass"]
    lbl = lambda f: "FAIL" if not ok else ("MIXING-MATTERS" if f >= 0.10 else ("MIXING-RARE" if f > 0.0 else "MIXING-ABSENT"))
    dec2, dec3 = lbl(s2["overall"]["frac_g_ge_005"]), lbl(s3["overall"]["frac_g_ge_005"])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = {
        "git_sha": sha,
        "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
                 "torch": torch.__version__, "scipy": scipy.__version__},
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"frozen_2design": "34400..34549", "extension_3design": "36000..36049"},
        "oracles": {"O1": o1, "O2": o2, "O3": o3, "O4": o4}, "decision": dec2, "decision_3design": dec3,
        "frozen_2design": {"overall": s2["overall"], "by_eps": s2["by_eps"]},
        "extension_3design": {"overall": s3["overall"], "by_eps": s3["by_eps"], "W_matrices": s3["w3_rows"]},
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done dec={dec2} (3d={dec3}) O1={o1['pass']} O2={o2['pass']} O3={o3['pass']} O4={o4['pass']}({o4['max_dev']:.2e}) "
          f"seeds={s2['overall']['n_material_seeds']}/150 wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
