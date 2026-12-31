"""P13 / L08 probe: §359 KL-ball common-prior mixed-design regret vs Pinsker TV (#2638 + A1)."""
from __future__ import annotations

import importlib.util, json, math, platform, random, subprocess, sys, time
from pathlib import Path
import mpmath as mp
import numpy as np
import scipy
from scipy.optimize import brentq, linprog, minimize
import torch

ROOT = Path(__file__).resolve().parents[2]
def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod); return mod

_ms, _tv = _load("ms_probe", "reports/p13-l08-multistate-rankings/probe.py"), _load("tv_probe", "reports/p13-l08-mixed-regret/probe.py")
rand_instance, rand_lik, rule_vectors = _ms.rand_instance, _ms.rand_lik, _ms.rule_vectors
nondominated, build_oracle_lp, tv_oracle, solve_master, f_vals = (
    _tv.nondominated, _tv.build_oracle_lp, _tv.oracle, _tv.solve_master, _tv.f_vals)
RHO_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]


def kl_f64(p: np.ndarray, pi0: np.ndarray) -> float:
    m = p > 0.0
    return float(np.sum(p[m] * np.log(p[m] / pi0[m]))) if np.any(m) else 0.0


def kl_mp30(p: np.ndarray, pi0: np.ndarray) -> float:
    with mp.workdps(30):
        return float(sum(mp.mpf(float(pk)) * mp.log(mp.mpf(float(pk)) / mp.mpf(float(qk))) for pk, qk in zip(p, pi0) if pk > 0.0))


def repair_prior(p: np.ndarray, pi0: np.ndarray, rho: float) -> tuple[np.ndarray, float]:
    q = np.maximum(np.asarray(p, dtype=np.float64), 0.0); s = float(q.sum())
    q = pi0.copy() if s <= 0.0 else q / s
    d_bar = kl_f64(q, pi0) * (1.0 + 1e-12) + 1e-14
    if d_bar > rho:
        a = rho / d_bar; q = np.maximum(a * q + (1.0 - a) * pi0, 0.0); q /= float(q.sum())
    return q, kl_f64(q, pi0)


def sigma_1d(b: np.ndarray, pi0: np.ndarray, rho: float) -> tuple[float, np.ndarray, float]:
    bmax = float(np.max(b)); smax = b >= bmax - 1e-14; pmax = float(np.sum(pi0[smax]))
    if rho >= -math.log(pmax) - 1e-14 or float(np.ptp(b)) <= 1e-14:
        return bmax, np.where(smax, pi0 / pmax, 0.0), 0.0
    def gap(eta: float) -> float:
        w = pi0 * np.exp((b - bmax) / eta); return kl_f64(w / float(np.sum(w)), pi0) - rho
    lo, hi = 1e-12, max(1.0, float(np.ptp(b)))
    while gap(lo) <= 0.0 and lo > 1e-300: lo *= 0.1
    while gap(hi) >= 0.0 and hi < 1e12: hi *= 4.0
    eta = brentq(gap, lo, hi, xtol=1e-13, rtol=1e-13, maxiter=200) if gap(lo) > 0.0 > gap(hi) else hi
    w = pi0 * np.exp((b - bmax) / eta); Z = float(np.sum(w))
    return bmax + eta * (rho + math.log(Z)), w / Z, float(eta)


def kl_branch(xi: np.ndarray, R_list: list[np.ndarray], a_ej: np.ndarray, pi0: np.ndarray, rho: float):
    K = len(pi0); act = [(xi[d], R_list[d]) for d in range(len(R_list)) if xi[d] > 0.0]
    ms = [len(R) for _, R in act]; mtot, offs = sum(ms), np.cumsum([0] + ms)
    b_of = lambda lam: sum(xd * (lam[offs[i] : offs[i + 1]] @ R) for i, (xd, R) in enumerate(act)) - a_ej
    if mtot == len(act):
        U, q_dual, _ = sigma_1d(b_of(np.ones(mtot)), pi0, rho)
    else:
        lam0 = np.concatenate([np.full(m, 1.0 / m) for m in ms])
        _, _, eta0 = sigma_1d(b_of(lam0), pi0, rho)
        def dual_obj(x: np.ndarray):
            lam, eta = x[:mtot], max(float(x[mtot]), 1e-12)
            b = b_of(lam); bm = float(np.max(b))
            w = pi0 * np.exp((b - bm) / eta); Z = float(np.sum(w)); q = w / Z
            g = np.empty(mtot + 1)
            for i, (xd, R) in enumerate(act): g[offs[i] : offs[i + 1]] = xd * (R @ q)
            g[mtot] = rho - kl_f64(q, pi0)
            return bm + eta * (rho + math.log(Z)), g
        cons = [{"type": "eq", "fun": lambda x, a=offs[i], b=offs[i + 1]: float(np.sum(x[a:b]) - 1.0),
                 "jac": lambda x, a=offs[i], b=offs[i + 1]: np.array([1.0 if a <= k < b else 0.0 for k in range(mtot + 1)])}
                for i in range(len(act))]
        res = minimize(dual_obj, np.append(lam0, max(eta0, 1e-2)), jac=True, method="SLSQP",
                       bounds=[(0.0, 1.0)] * mtot + [(1e-10, None)], constraints=cons, options={"ftol": 1e-13, "maxiter": 200})
        lam = np.maximum(res.x[:mtot], 0.0)
        for i in range(len(act)):
            s = float(lam[offs[i] : offs[i + 1]].sum())
            lam[offs[i] : offs[i + 1]] = lam[offs[i] : offs[i + 1]] / s if s > 0 else 1.0 / ms[i]
        U, q_dual, _ = sigma_1d(b_of(lam), pi0, rho)
        A_ub, A_eq, c_lp = np.zeros((K, mtot + 1)), np.zeros((len(act), mtot + 1)), np.zeros(mtot + 1)
        A_ub[:, mtot], c_lp[mtot] = -1.0, 1.0
        for i, (xd, R) in enumerate(act): A_ub[:, offs[i] : offs[i + 1]], A_eq[i, offs[i] : offs[i + 1]] = xd * R.T, 1.0
        lp = linprog(c_lp, A_ub=A_ub, b_ub=a_ej, A_eq=A_eq, b_eq=np.ones(len(act)),
                     bounds=[(0.0, 1.0)] * mtot + [(None, None)], method="highs")
        if lp.status == 0 and float(lp.fun) < U:
            U, b_lp = float(lp.fun), b_of(lp.x[:mtot]); smax = b_lp >= float(np.max(b_lp)) - 1e-12
            if rho >= -math.log(float(np.sum(pi0[smax]))) - 1e-12: q_dual = np.where(smax, pi0 / float(np.sum(pi0[smax])), 0.0)
    def eval_p(p: np.ndarray):
        q, klv = repair_prior(p, pi0, rho)
        return sum(xd * float((R @ q).min()) for xd, R in act) - float(a_ej @ q), q, klv
    L, best_q, best_kl = eval_p(q_dual)
    if U - L > 1e-9:
        A_n, c_pr = len(act), np.concatenate([-np.array([xd for xd, _ in act]), a_ej])
        p_cons = [{"type": "eq", "fun": lambda y: float(np.sum(y[A_n:]) - 1.0), "jac": lambda y: np.array([0.0] * A_n + [1.0] * K)}]
        for i, (_, R) in enumerate(act):
            for rr in R:
                jv = np.zeros(A_n + K); jv[i], jv[A_n:] = -1.0, rr
                p_cons.append({"type": "ineq", "fun": lambda y, i=i, rr=rr: float(rr @ y[A_n:] - y[i]), "jac": lambda y, jv=jv: jv})
        p_cons.append({"type": "ineq", "fun": lambda y: rho - kl_f64(np.maximum(y[A_n:], 0.0), pi0),
                       "jac": lambda y: np.concatenate([np.zeros(A_n), -(np.log(np.maximum(y[A_n:], 1e-300) / pi0) + 1.0)])})
        for p_init in (best_q, pi0):
            y0 = np.concatenate([[float((R @ p_init).min()) for _, R in act], p_init])
            rp = minimize(lambda y: (float(c_pr @ y), c_pr), y0, jac=True, method="SLSQP",
                          bounds=[(None, None)] * A_n + [(0.0, 1.0)] * K, constraints=p_cons, options={"ftol": 1e-13, "maxiter": 200})
            v2, q2, kl2 = eval_p(rp.x[A_n:])
            if v2 > L: L, best_q, best_kl = v2, q2, kl2
            if U - L <= 1e-9: break
    return L, U, best_q, best_kl


def kl_oracle(xi: np.ndarray, R_list: list[np.ndarray], costs: np.ndarray, pi0: np.ndarray, rho: float, kl_log: list):
    D, c_xi = len(R_list), float(xi @ costs)
    w_L, w_U, bL, bU, bq, be = np.zeros(D), np.zeros(D), -float("inf"), -float("inf"), pi0.copy(), 0
    for e, Re in enumerate(R_list):
        eL, eU = -float("inf"), -float("inf")
        for a_ej in Re:
            lo, hi, q, klv = kl_branch(xi, R_list, a_ej, pi0, rho)
            kl_log.append((klv, rho, q.copy(), pi0.copy()))
            vL, vU = lo + c_xi - float(costs[e]), hi + c_xi - float(costs[e])
            eL, eU = max(eL, vL), max(eU, vU)
            if vL > bL: bL, bq, be = vL, q, e
            if vU > bU: bU = vU
        w_L[e], w_U[e] = eL, eU
    return bL, bU, bq, be, w_L, w_U


def solve_3d_kl(R_list: list[np.ndarray], costs: np.ndarray, pi0: np.ndarray, rho: float, kl_log: list, cap: int = 50):
    D = len(R_list); WL, WU = np.zeros((D, D)), np.zeros((D, D))
    for d in range(D):
        ed = np.zeros(D); ed[d] = 1.0
        _, _, _, _, wL, wU = kl_oracle(ed, R_list, costs, pi0, rho, kl_log)
        WL[d], WU[d], WL[d, d], WU[d, d] = wL, wU, 0.0, 0.0
    pL, pU = float(WL.max(axis=1).min()), float(WU.max(axis=1).min())
    hL, _, _ = solve_master([WL[:, e] for e in range(D)], D); hU, _, _ = solve_master([WU[:, e] for e in range(D)], D)
    xi, L, U, S_rows, iters = np.full(D, 1.0 / D), 0.0, float("inf"), [], 0
    for it in range(1, cap + 1):
        iters = it; _, oU, q, e, _, _ = kl_oracle(xi, R_list, costs, pi0, rho, kl_log); U = min(U, oU)
        fv = f_vals(R_list, costs, q); S_rows.append(fv - fv[e]); L, xi, _ = solve_master(S_rows, D)
        if U - L <= 1e-8: break
    return {"pL": pL, "pU": pU, "gL": L, "gU": U, "hL": hL, "hU": hU, "iters": iters, "cap_hit": int(U - L > 1e-8)}


def run_o1(kl_log: list) -> dict:
    L, pi0, costs = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0.5, 0.5]), np.zeros(3)
    Ps = [np.array([[1/2, 1/2], [0.0, 1.0]]), np.array([[5/6, 1/6], [1/6, 5/6]]), np.array([[1.0, 0.0], [1/2, 1/2]])]
    R_list = [nondominated(rule_vectors(L, P)) for P in Ps]
    r01, r10, rl2 = (solve_3d_kl(R_list, costs, pi0, r, kl_log) for r in (0.01, 0.1, math.log(2.0)))
    t10 = 0.0265639797474
    errs = [max(abs(r01["gL"]), abs(r01["gU"])), max(abs(r10["gL"] - t10), abs(r10["gU"] - t10)),
            max(abs(rl2["gL"] - 1/18), abs(rl2["gU"] - 1/18)), max(abs(rl2["hL"] - 1/12), abs(rl2["hU"] - 1/12))]
    return {"pass": max(errs) <= 1e-8, "rho_0.01": r01, "rho_0.1": r10, "rho_log2": rl2, "errs": errs}


def main():
    t0, c0 = time.perf_counter(), time.process_time(); kl_log: list = []
    o1 = run_o1(kl_log); widths, lu_viol, o3_viols, o4_max_err, o4_viol = [], 0, [], 0.0, 0
    labels = [f"{r:g}" for r in RHO_GRID] + ["rho_full"]; by_rho, mat_seeds = {lb: [] for lb in labels}, set()
    for i in range(150):
        seed = 34400 + i; L, pi0, P1, P2, c1, c2 = rand_instance(random.Random(seed), 3)
        R_list, costs = [nondominated(rule_vectors(L, P)) for P in (P1, P2)], np.array([c1, c2])
        lp_data, rho_full = build_oracle_lp(R_list, pi0), math.log(1.0 / float(np.min(pi0)))
        for lb, rho in list(zip(labels[:-1], RHO_GRID)) + [("rho_full", rho_full)]:
            _, _, _, _, w0L, w0U = kl_oracle(np.array([1.0, 0.0]), R_list, costs, pi0, rho, kl_log)
            _, _, _, _, w1L, w1U = kl_oracle(np.array([0.0, 1.0]), R_list, costs, pi0, rho, kl_log)
            aL, aU, bL, bU = float(w0L[1]), float(w0U[1]), float(w1L[0]), float(w1U[0])
            for lo, hi in ((aL, aU), (bL, bU)): widths.append(max(0.0, hi - lo)); lu_viol += int(lo > hi + 1e-12)
            r_tv = 1.0 if lb == "rho_full" else min(1.0, math.sqrt(rho / 2.0))
            _, _, _, tw0, _, _ = tv_oracle(np.array([1.0, 0.0]), R_list, costs, lp_data, r_tv)
            _, _, _, tw1, _, _ = tv_oracle(np.array([0.0, 1.0]), R_list, costs, lp_data, r_tv)
            ta, tb = float(tw0[1]), float(tw1[0])
            if aU > ta + 1e-9 or bU > tb + 1e-9: o3_viols.append({"seed": seed, "rho": lb, "diff": max(aU - ta, bU - tb)})
            if lb == "rho_full":
                err = max(abs(aL - ta), abs(aU - ta), abs(bL - tb), abs(bU - tb))
                o4_max_err = max(o4_max_err, err); o4_viol += int(err > 1e-6)
            pL = max(0.0, min(aL, bL))
            gL = min(aL / (aL + bU), bL / (aU + bL)) if pL > 1e-9 else 0.0
            gU = min(0.5, aU / (aU + bL), bU / (aL + bU)) if pL > 1e-9 else 0.0
            tp = max(0.0, min(ta, tb)); tg = min(ta, tb) / (ta + tb) if tp > 1e-9 else 0.0
            if lb != "rho_full" and pL > 1e-9 and gL >= 0.05: mat_seeds.add(seed)
            by_rho[lb].append({"pL": pL, "gL": gL, "gU": gU, "tp": tp, "tg": tg})
    s3_recs = []
    for i in range(50):
        rng = random.Random(36000 + i); L, pi0, P1, P2, c1, c2 = rand_instance(rng, 3)
        P3, c3 = rand_lik(rng, 3, rng.choice((1, 2, 3))), rng.randint(0, 10) / 100.0
        R_list, costs = [nondominated(rule_vectors(L, P)) for P in (P1, P2, P3)], np.array([c1, c2, c3])
        for rho in RHO_GRID:
            r = solve_3d_kl(R_list, costs, pi0, rho, kl_log)
            widths.append(max(0.0, r["gU"] - r["gL"])); lu_viol += int(r["gL"] > r["gU"] + 1e-12); s3_recs.append(r)
    top_chk = sorted(kl_log, key=lambda x: x[0], reverse=True)[:20] + sorted(kl_log, key=lambda x: x[0] - x[1], reverse=True)[:20]
    mp_viols = [float(kl_mp30(q, pi0) - rho) for _, rho, q, pi0 in top_chk if kl_mp30(q, pi0) > rho]
    o2 = {"pass": lu_viol == 0 and len(mp_viols) == 0, "lu_viol": lu_viol, "mp30_viol": len(mp_viols),
          "max_width": float(max(widths)), "p95_width": float(np.percentile(widths, 95))}
    o3, o4 = {"pass": len(o3_viols) == 0, "violations": o3_viols}, {"pass": o4_viol == 0, "violations": o4_viol, "max_err": o4_max_err}
    rows_tbl = {}
    for lb in labels:
        rs = by_rho[lb]; n_all = len(rs); elig = [r for r in rs if r["pL"] > 1e-9]
        mat, unres = sum(int(r["gL"] >= 0.05) for r in elig), sum(int(r["gL"] < 0.05 <= r["gU"]) for r in elig)
        gm = [0.5 * (r["gL"] + r["gU"]) for r in elig]
        tv_e = [r for r in rs if r["tp"] > 1e-9]; tv_m = sum(int(r["tg"] >= 0.05) for r in tv_e)
        jt = [r for r in rs if r["pL"] > 1e-9 and r["tp"] > 1e-9]
        gt = sum(int(r["gL"] > r["tg"] + 1e-8) for r in jt); lt = sum(int(r["gU"] < r["tg"] - 1e-8) for r in jt)
        eq = sum(int(r["gL"] >= r["tg"] - 1e-8 and r["gU"] <= r["tg"] + 1e-8) for r in jt)
        rows_tbl[lb] = {
            "n_all": n_all, "kl_elig": len(elig), "kl_mat": mat, "kl_unres": unres,
            "kl_mat_frac_elig": mat / len(elig) if elig else 0.0, "kl_mat_frac_all": mat / n_all,
            "kl_med_g": float(np.median(gm)) if gm else 0.0, "kl_max_g": float(max(gm)) if gm else 0.0,
            "tv_elig": len(tv_e), "tv_mat": tv_m, "tv_mat_frac_elig": tv_m / len(tv_e) if tv_e else 0.0,
            "tv_mat_frac_all": tv_m / n_all, "tv_med_g": float(np.median([r["tg"] for r in tv_e])) if tv_e else 0.0,
            "tv_max_g": float(max(r["tg"] for r in tv_e)) if tv_e else 0.0,
            "joint_elig": len(jt), "kl_gt_tv": gt, "kl_eq_tv": eq, "kl_lt_tv": lt, "kl_vs_tv_unres": len(jt) - gt - eq - lt}
    grid_rows = [rows_tbl[lb] for lb in labels[:-1]]
    tot_e, tot_m, tot_u = sum(r["kl_elig"] for r in grid_rows), sum(r["kl_mat"] for r in grid_rows), sum(r["kl_unres"] for r in grid_rows)
    ok_all, ge20 = o1["pass"] and o2["pass"] and o3["pass"] and o4["pass"], [r for r in grid_rows if r["kl_elig"] >= 20]
    if not ok_all or (tot_e > 0 and tot_u / tot_e > 0.01): dec = "BRACKET-LIMITED"
    elif not ge20: dec = "INSUFFICIENT-ELIGIBLE"
    elif all(r["kl_mat_frac_elig"] >= 0.5 for r in ge20): dec = "KL-MATTERS"
    elif tot_e > 0 and tot_m / tot_e < 0.1: dec = "KL-RARE"
    else: dec = "KL-PARTIAL"
    s3_e = [r for r in s3_recs if r["pL"] > 1e-9]; s3_m = sum(int(1.0 - r["gU"] / r["pL"] >= 0.05) for r in s3_e)
    s3_u = sum(int(r["cap_hit"] or (1.0 - r["gU"] / r["pL"] < 0.05 <= 1.0 - r["gL"] / r["pU"])) for r in s3_e)
    s3_hg = [(0.5 * (r["hL"] + r["hU"]) - 0.5 * (r["gL"] + r["gU"])) / (0.5 * (r["hL"] + r["hU"])) for r in s3_recs if r["hL"] > 1e-9]
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = {
        "git_sha": sha, "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
                                 "torch": torch.__version__, "scipy": scipy.__version__, "mpmath": mp.__version__},
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"frozen_2design": "34400..34549", "extension_3design": "36000..36049"},
        "oracles": {"O1": o1, "O2": o2, "O3": o3, "O4": o4}, "decision": dec,
        "grid_totals": {"n_all": 750, "kl_elig": tot_e, "kl_mat": tot_m, "kl_unres": tot_u,
                        "kl_mat_frac_elig": tot_m / tot_e if tot_e else 0.0, "kl_mat_frac_all": tot_m / 750,
                        "n_material_seeds": len(mat_seeds), "n_seeds": 150},
        "by_rho": rows_tbl,
        "extension_3design": {
            "n_all": len(s3_recs), "n_elig": len(s3_e), "n_mat": s3_m, "n_unres": s3_u,
            "mat_frac_elig": s3_m / len(s3_e) if s3_e else 0.0, "mat_frac_all": s3_m / len(s3_recs),
            "cap_hits": sum(r["cap_hit"] for r in s3_recs),
            "surrogate_gap_median": float(np.median(s3_hg)) if s3_hg else 0.0,
            "surrogate_gap_max": float(max(s3_hg)) if s3_hg else 0.0,
            "n_surrogate_strict": sum(int(r["hL"] - r["gU"] > 1e-9) for r in s3_recs)}}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done dec={dec} O1={o1['pass']} O2={o2['pass']} O3={o3['pass']} O4={o4['pass']} maxw={o2['max_width']:.2e} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")

if __name__ == "__main__":
    main()
