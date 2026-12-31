"""P13 / L08 probe: §353 common-prior mixed-design regret on frozen K = 3 instances (#2600)."""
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
    keep = []
    for i in range(len(R)):
        if any(np.all(R[j] <= R[i] + tol) and (np.any(R[j] < R[i] - tol) or j < i) for j in range(len(R)) if j != i):
            continue
        keep.append(i)
    return R[keep]


def build_oracle_lp(R_list: list[np.ndarray], p: np.ndarray):
    K, D = len(p), len(R_list)
    nv = 2 * K + D
    n_rules = sum(len(R) for R in R_list)
    A_ub = np.zeros((2 * K + 1 + n_rules, nv), dtype=np.float64)
    b_ub = np.zeros(2 * K + 1 + n_rules, dtype=np.float64)
    for k in range(K):
        A_ub[k, k], A_ub[k, K + D + k], b_ub[k] = 1.0, -1.0, p[k]
        A_ub[K + k, k], A_ub[K + k, K + D + k], b_ub[K + k] = -1.0, -1.0, -p[k]
    A_ub[2 * K, K + D :] = 1.0
    row = 2 * K + 1
    for d, R in enumerate(R_list):
        m = len(R)
        A_ub[row : row + m, :K] = -R
        A_ub[row : row + m, K + d] = 1.0
        row += m
    A_eq = np.zeros((1, nv), dtype=np.float64)
    A_eq[0, :K] = 1.0
    bnds = [(0.0, 1.0)] * K + [(None, None)] * D + [(0.0, None)] * K
    return A_ub, b_ub, A_eq, np.array([1.0], dtype=np.float64), bnds


def f_vals(R_list: list[np.ndarray], costs: np.ndarray, pi: np.ndarray) -> np.ndarray:
    return np.array([float((R @ pi).min()) + float(c) for R, c in zip(R_list, costs)], dtype=np.float64)


def oracle(xi: np.ndarray, R_list: list[np.ndarray], costs: np.ndarray, lp_data, eps: float):
    A_ub, b_ub0, A_eq, b_eq, bnds = lp_data
    K, D = len(R_list[0][0]), len(R_list)
    b_ub = b_ub0.copy()
    b_ub[2 * K] = 2.0 * eps
    c_const = float(xi @ costs)
    c_base = np.zeros(2 * K + D, dtype=np.float64)
    c_base[K : K + D] = -xi
    best_v, best_pi, best_e, non_opt = -float("inf"), None, 0, 0
    w_row = np.zeros(D, dtype=np.float64)
    all_ej = []
    for e, Re in enumerate(R_list):
        best_e_v = -float("inf")
        for a_ej in Re:
            c_obj = c_base.copy()
            c_obj[:K] = a_ej
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")
            if res.status != 0:
                non_opt += 1
                continue
            val = float(-res.fun) + c_const - float(costs[e])
            pi = res.x[:K]
            all_ej.append((val, pi, e))
            if val > best_e_v:
                best_e_v = val
            if val > best_v:
                best_v, best_pi, best_e = val, pi, e
        w_row[e] = best_e_v
    return best_v, best_pi, best_e, w_row, all_ej, non_opt


def solve_master(W_rows: list[np.ndarray], D: int):
    m = len(W_rows)
    A_ub = np.hstack([np.array(W_rows, dtype=np.float64), -np.ones((m, 1), dtype=np.float64)])
    b_ub = np.zeros(m, dtype=np.float64)
    A_eq = np.zeros((1, D + 1), dtype=np.float64)
    A_eq[0, :D] = 1.0
    c = np.zeros(D + 1, dtype=np.float64)
    c[D] = 1.0
    bnds = [(0.0, 1.0)] * D + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")
    return float(res.fun), res.x[:D], int(res.status != 0)


def solve_pair(R_list: list[np.ndarray], costs: np.ndarray, lp_data, eps: float, cap: int = 50):
    D = len(R_list)
    non_opt, o3_viol, max_lu_gap = 0, 0, 0.0
    W_mat = np.zeros((D, D), dtype=np.float64)
    pure_all_ej = []
    for d in range(D):
        e_d = np.zeros(D, dtype=np.float64)
        e_d[d] = 1.0
        _, _, _, w_row, all_ej, no = oracle(e_d, R_list, costs, lp_data, eps)
        non_opt += no
        W_mat[d] = w_row
        W_mat[d, d] = 0.0
        pure_all_ej.append(all_ej)
    g_pure_vec = W_mat.max(axis=1)
    d_star = int(np.argmin(g_pure_vec))
    g_pure = float(g_pure_vec[d_star])
    h_star, _, no_h = solve_master([W_mat[:, e] for e in range(D)], D)
    non_opt += no_h

    # §353(c) no-mixing LP over active witnesses of d*
    act_vecs = []
    for val, pi, e in pure_all_ej[d_star]:
        if val >= g_pure - 1e-10:
            fv = f_vals(R_list, costs, pi)
            act_vecs.append(fv - fv[e])
    if g_pure <= 1e-10 or not act_vecs:
        nomix_pred = True
    else:
        M = np.array(act_vecs, dtype=np.float64)  # (W_act, D)
        W_act = len(M)
        A_ub = np.hstack([-M.T, np.ones((D, 1), dtype=np.float64)])
        A_eq = np.zeros((1, W_act + 1), dtype=np.float64)
        A_eq[0, :W_act] = 1.0
        c = np.zeros(W_act + 1, dtype=np.float64)
        c[W_act] = -1.0
        res_nm = linprog(c, A_ub=A_ub, b_ub=np.zeros(D), A_eq=A_eq, b_eq=np.array([1.0]),
                         bounds=[(0.0, 1.0)] * W_act + [(None, None)], method="highs")
        non_opt += int(res_nm.status != 0)
        nomix_pred = float(-res_nm.fun) >= g_pure - 1e-9

    # §353(b) cutting-plane loop from S = empty, start xi = (1/D, ..., 1/D)
    xi = np.full(D, 1.0 / D, dtype=np.float64)
    xi_best = xi.copy()
    L, U, S_rows, iters = 0.0, float("inf"), [], 0
    for it in range(1, cap + 1):
        iters = it
        val, pi, e, _, _, no = oracle(xi, R_list, costs, lp_data, eps)
        non_opt += no
        if val < U:
            U, xi_best = val, xi.copy()
        max_lu_gap = max(max_lu_gap, L - U)
        if L > U + 1e-12:
            o3_viol += 1
        if U - L <= 1e-10:
            break
        fv = f_vals(R_list, costs, pi)
        S_rows.append(fv - fv[e])
        L, xi, no_m = solve_master(S_rows, D)
        non_opt += no_m
        max_lu_gap = max(max_lu_gap, L - U)
        if L > U + 1e-12:
            o3_viol += 1
        if U - L <= 1e-10:
            break
    cap_hit = int(U - L > 1e-10)
    return {
        "g_pure": g_pure, "g_star": U, "h_star": h_star, "xi_star": xi_best,
        "L": L, "U": U, "iters": iters, "cap_hit": cap_hit, "nomix_pred": nomix_pred,
        "non_opt": non_opt, "o3_viol": o3_viol, "max_lu_gap": max_lu_gap,
    }


def make_simplex_grid_k3(n: int = 400) -> np.ndarray:
    pts = [[i / n, j / n, (n - i - j) / n] for i in range(n + 1) for j in range(n + 1 - i)]
    return np.array(pts, dtype=np.float64)


def grid_eval_g(xi: np.ndarray, R_list: list[np.ndarray], costs: np.ndarray, p: np.ndarray, eps: float, grid: np.ndarray) -> float:
    tv = 0.5 * np.abs(grid - p[None, :]).sum(axis=1)
    pts = np.vstack([grid[tv <= eps + 1e-12], p[None, :]])
    F = np.stack([(pts @ R.T).min(axis=1) + c for R, c in zip(R_list, costs)], axis=1)
    return float((F @ xi - F.min(axis=1)).max())


def run_o1() -> dict:
    L = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    p = np.array([0.5, 0.5], dtype=np.float64)
    Ps = [np.array([[1/2, 1/2], [0.0, 1.0]]), np.array([[5/6, 1/6], [1/6, 5/6]]), np.array([[1.0, 0.0], [1/2, 1/2]])]
    costs = np.zeros(3, dtype=np.float64)
    R_list = [nondominated(rule_vectors(L, P)) for P in Ps]
    lp_data = build_oracle_lp(R_list, p)
    res = solve_pair(R_list, costs, lp_data, 0.5)
    # Exact Fraction check on the six cell vertices p in {0, 1/6, 1/3, 2/3, 5/6, 1}
    xi_f = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    verts = [Fraction(0), Fraction(1, 6), Fraction(1, 3), Fraction(2, 3), Fraction(5, 6), Fraction(1)]
    g_frac = max(
        xi_f[0] * min(pv / 2, 1 - pv) + xi_f[1] * min(pv, Fraction(1, 6), 1 - pv) + xi_f[2] * min(pv, (1 - pv) / 2)
        - min(min(pv / 2, 1 - pv), min(pv, Fraction(1, 6), 1 - pv), min(pv, (1 - pv) / 2))
        for pv in verts
    )
    g_err = abs(res["g_star"] - 1.0 / 18.0)
    h_err = abs(res["h_star"] - 1.0 / 12.0)
    xi_err = float(np.max(np.abs(res["xi_star"] - 1.0 / 3.0)))
    ok = (g_err <= 1e-12) and (h_err <= 1e-12) and (xi_err <= 1e-8) and (g_frac == Fraction(1, 18)) and (res["non_opt"] == 0)
    return {
        "pass": ok, "g_star": res["g_star"], "h_star": res["h_star"], "xi_star": [float(x) for x in res["xi_star"]],
        "g_err": g_err, "h_err": h_err, "xi_err": xi_err, "exact_fraction": str(g_frac), "iters": res["iters"],
    }


def summarize_records(recs: list[dict]) -> dict:
    pos = [r for r in recs if r["g_pure"] > 1e-9]
    gs = [(r["g_pure"] - r["g_star"]) / r["g_pure"] for r in pos]
    h_pos = [(r["h_star"] - r["g_star"]) / r["h_star"] for r in recs if r["h_star"] > 1e-9]
    agree = sum(int(r["nomix_pred"] == (r["g_pure"] <= 1e-9 or (r["g_pure"] - r["g_star"]) / r["g_pure"] <= 1e-9)) for r in recs)
    iters = [r["iters"] for r in recs]
    return {
        "n_pairs": len(recs), "n_pos": len(pos),
        "n_g_ge_005": sum(int(g >= 0.05) for g in gs),
        "frac_g_ge_005": sum(int(g >= 0.05) for g in gs) / len(pos) if pos else 0.0,
        "median_g": float(np.median(gs)) if gs else 0.0,
        "max_g": float(max(gs)) if gs else 0.0,
        "median_h_gain": float(np.median(h_pos)) if h_pos else 0.0,
        "frac_nomix_pred": sum(int(r["nomix_pred"]) for r in recs) / len(recs) if recs else 0.0,
        "nomix_agree_frac": agree / len(recs) if recs else 0.0,
        "nomix_disagree": len(recs) - agree,
        "iters_median": float(np.median(iters)) if iters else 0.0,
        "iters_max": int(max(iters)) if iters else 0,
        "cap_hits": sum(r["cap_hit"] for r in recs),
    }


def label_decision(frac: float, ok: bool) -> str:
    if not ok:
        return "FAIL"
    return "MIXING-MATTERS" if frac >= 0.10 else ("MIXING-RARE" if frac > 0.0 else "MIXING-ABSENT")


def run_suite(n_inst: int, seed_base: int, three_design: bool, grid: np.ndarray | None = None):
    all_recs, by_eps = [], {e: [] for e in RADII}
    o2_rows, non_opt, o3_viol, max_lu_gap = [], 0, 0, 0.0
    pair_idx = 0
    for i in range(n_inst):
        rng = random.Random(seed_base + i)
        L, p, P1, P2, c1, c2 = rand_instance(rng, 3)
        Ps, cs = [P1, P2], [c1, c2]
        if three_design:
            Ps.append(rand_lik(rng, 3, rng.choice((1, 2, 3))))
            cs.append(rng.randint(0, 10) / 100.0)
        R_list = [nondominated(rule_vectors(L, P)) for P in Ps]
        costs = np.array(cs, dtype=np.float64)
        lp_data = build_oracle_lp(R_list, p)
        for eps in RADII:
            r = solve_pair(R_list, costs, lp_data, eps)
            non_opt += r["non_opt"]
            o3_viol += r["o3_viol"]
            max_lu_gap = max(max_lu_gap, r["max_lu_gap"])
            if grid is not None and pair_idx < 20:
                gv = grid_eval_g(r["xi_star"], R_list, costs, p, eps, grid)
                diff = r["g_star"] - gv
                o2_rows.append({"idx": pair_idx, "inst": i, "eps": eps, "lp": r["g_star"], "grid": gv, "diff": diff,
                                "ok": (-1e-12 <= diff) and (diff <= 1e-2 * max(1.0, r["g_star"]))})
            pair_idx += 1
            rec = {k: r[k] for k in ("g_pure", "g_star", "h_star", "iters", "cap_hit", "nomix_pred")}
            all_recs.append(rec)
            by_eps[eps].append(rec)
    return {
        "overall": summarize_records(all_recs),
        "by_eps": {f"{e:.1f}": summarize_records(by_eps[e]) for e in RADII},
        "non_opt": non_opt, "o3_viol": o3_viol, "max_lu_gap": max_lu_gap, "o2_rows": o2_rows,
    }


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    o1 = run_o1()
    print(f"[O1] pass={o1['pass']} g_err={o1['g_err']:.2e} h_err={o1['h_err']:.2e} xi_err={o1['xi_err']:.2e}", flush=True)
    grid = make_simplex_grid_k3(400)
    s2 = run_suite(150, 34400, False, grid)
    print(f"[2-design] frac={s2['overall']['frac_g_ge_005']:.4f} med_g={s2['overall']['median_g']:.4f} max_g={s2['overall']['max_g']:.4f} agree={s2['overall']['nomix_agree_frac']:.4f}", flush=True)
    s3 = run_suite(50, 36000, True, None)
    print(f"[3-design] frac={s3['overall']['frac_g_ge_005']:.4f} med_g={s3['overall']['median_g']:.4f} max_g={s3['overall']['max_g']:.4f} agree={s3['overall']['nomix_agree_frac']:.4f}", flush=True)

    o2_ok = all(r["ok"] for r in s2["o2_rows"]) and len(s2["o2_rows"]) == 20
    o2 = {"pass": o2_ok, "n": len(s2["o2_rows"]), "min_diff": min(r["diff"] for r in s2["o2_rows"]),
          "max_rel_diff": max(r["diff"] / max(1.0, r["lp"]) for r in s2["o2_rows"]), "rows": s2["o2_rows"]}
    tot_non_opt = s2["non_opt"] + s3["non_opt"]
    tot_o3_viol = s2["o3_viol"] + s3["o3_viol"]
    tot_cap = s2["overall"]["cap_hits"] + s3["overall"]["cap_hits"]
    o3 = {"pass": (tot_o3_viol == 0 and tot_non_opt == 0), "lu_violations": tot_o3_viol,
          "max_lu_gap": max(s2["max_lu_gap"], s3["max_lu_gap"]), "non_opt": tot_non_opt, "cap_hits": tot_cap}
    all_ok = o1["pass"] and o2["pass"] and o3["pass"]
    dec2 = label_decision(s2["overall"]["frac_g_ge_005"], all_ok)
    dec3 = label_decision(s3["overall"]["frac_g_ge_005"], all_ok)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = {
        "git_sha": sha,
        "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
                 "torch": torch.__version__, "scipy": scipy.__version__},
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"frozen_2design": "34400..34549", "extension_3design": "36000..36049"},
        "oracles": {"O1": o1, "O2": o2, "O3": o3},
        "decision": dec2, "decision_3design": dec3,
        "frozen_2design": {"overall": s2["overall"], "by_eps": s2["by_eps"]},
        "extension_3design": {"overall": s3["overall"], "by_eps": s3["by_eps"]},
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={dec2} (3d={dec3}) O1={o1['pass']} O2={o2['pass']} O3={o3['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
