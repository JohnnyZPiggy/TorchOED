"""P13 / L08 research probe: exact LP M vs W ranking disagreements for K = 3, 4 states under TV ambiguity (#2517)."""
from __future__ import annotations

import importlib.util, itertools, json, platform, random, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import linprog
import torch
from torchoed.criteria.decision import robust_evsi

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("two_state_probe", ROOT / "reports/p13-l08-two-state-switches/probe.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
eval_MWH, eval_V, exp_data, rand_lik_k2 = _mod.eval_MWH, _mod.eval_V, _mod.exp_data, _mod.rand_lik

RADII = [j / 50.0 for j in range(51)]
sgn = lambda x: 1 if x > 1e-9 else (-1 if x < -1e-9 else 0)


def rand_lik(rng: random.Random, K: int, Y: int) -> np.ndarray:
    rows = []
    for _ in range(K):
        while (s := sum(r := [rng.randint(0, 9) for _ in range(Y)])) == 0:
            pass
        rows.append([x / s for x in r])
    return np.array(rows, dtype=np.float64)


def rand_instance(rng: random.Random, K: int):
    L = np.array([[0.0 if a == k else float(rng.randint(1, 9)) for k in range(K)] for a in range(K)], dtype=np.float64)
    p_raw = [rng.randint(1, 9) for _ in range(K)]
    p = np.array([x / sum(p_raw) for x in p_raw], dtype=np.float64)
    P1 = rand_lik(rng, K, rng.choice((1, 2, 3)))
    P2 = rand_lik(rng, K, rng.choice((1, 2, 3)))
    c1, c2 = rng.randint(0, 10) / 100.0, rng.randint(0, 10) / 100.0
    return L, p, P1, P2, c1, c2


def build_lp(L: np.ndarray, p: np.ndarray, P: np.ndarray):
    K, Y = P.shape
    nv = 2 * K + Y
    n_ub = 2 * K + 1 + K * Y
    A_ub = np.zeros((n_ub, nv), dtype=np.float64)
    b_ub = np.zeros(n_ub, dtype=np.float64)
    for k in range(K):
        A_ub[k, k], A_ub[k, K + k], b_ub[k] = 1.0, -1.0, p[k]
        A_ub[K + k, k], A_ub[K + k, K + k], b_ub[K + k] = -1.0, -1.0, -p[k]
    A_ub[2 * K, K : 2 * K] = 1.0
    row = 2 * K + 1
    for y in range(Y):
        for a in range(K):
            A_ub[row, :K] = -(L[a, :] * P[:, y])
            A_ub[row, 2 * K + y] = 1.0
            row += 1
    A_eq = np.zeros((1, nv), dtype=np.float64)
    A_eq[0, :K] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * (2 * K) + [(0.0, None)] * Y
    c_base = np.zeros(nv, dtype=np.float64)
    c_base[2 * K :] = -1.0
    return A_ub, b_ub, A_eq, b_eq, bounds, c_base


def bayes_risk(L: np.ndarray, P: np.ndarray, pi: np.ndarray) -> float:
    return float(sum(min(float((L[a, :] * P[:, y] * pi).sum()) for a in range(L.shape[0])) for y in range(P.shape[1])))


def rule_vectors(L: np.ndarray, P: np.ndarray) -> np.ndarray:
    K, Y = P.shape
    vecs = []
    for rho in itertools.product(range(K), repeat=Y):
        c = np.zeros(K, dtype=np.float64)
        for y, a in enumerate(rho):
            c += L[a, :] * P[:, y]
        vecs.append(c)
    return np.array(vecs, dtype=np.float64)


def solve_instance_radii(L: np.ndarray, p: np.ndarray, P1: np.ndarray, P2: np.ndarray, c1: float, c2: float, radii: list[float]):
    lp1 = build_lp(L, p, P1)
    lp2 = build_lp(L, p, P2)
    rv2 = rule_vectors(L, P2)
    H = (bayes_risk(L, P1, p) + c1) - (bayes_risk(L, P2, p) + c2)
    rows, non_opt, o2_viol = [], 0, 0
    K = L.shape[0]
    for eps in radii:
        A1, b1, Aeq1, beq1, bnd1, cb1 = lp1
        A2, b2, Aeq2, beq2, bnd2, cb2 = lp2
        b1 = b1.copy(); b1[2 * K] = 2.0 * eps
        b2 = b2.copy(); b2[2 * K] = 2.0 * eps
        r1 = linprog(cb1, A_ub=A1, b_ub=b1, A_eq=Aeq1, b_eq=beq1, bounds=bnd1, method="highs")
        r2 = linprog(cb2, A_ub=A2, b_ub=b2, A_eq=Aeq2, b_eq=beq2, bounds=bnd2, method="highs")
        non_opt += int(r1.status != 0) + int(r2.status != 0)
        V1, V2 = float(-r1.fun), float(-r2.fun)
        M = (V1 + c1) - (V2 + c2)
        W = -float("inf")
        for c_rho in rv2:
            c_obj = cb1.copy()
            c_obj[:K] = c_rho
            rw = linprog(c_obj, A_ub=A1, b_ub=b1, A_eq=Aeq1, b_eq=beq1, bounds=bnd1, method="highs")
            non_opt += int(rw.status != 0)
            W = max(W, float(-rw.fun) + c1 - c2)
        if M > W + 1e-9:
            o2_viol += 1
        rows.append((V1, V2, M, W, H))
    return rows, non_opt, o2_viol


def run_o1_k2():
    max_err, non_opt, o2_viol = 0.0, 0, 0
    for i in range(50):
        rng = random.Random(35400 + i)
        l1, l2 = Fraction(rng.randint(1, 9), rng.randint(1, 9)), Fraction(rng.randint(1, 9), rng.randint(1, 9))
        p_f = Fraction(rng.randint(1, 19), 20)
        P1_f, P2_f = rand_lik_k2(rng, rng.choice((1, 2, 3, 4))), rand_lik_k2(rng, rng.choice((1, 2, 3, 4)))
        c1_f, c2_f = Fraction(rng.randint(0, 10), 100), Fraction(rng.randint(0, 10), 100)
        ed1, ed2 = exp_data(P1_f, l1, l2), exp_data(P2_f, l1, l2)
        L = np.array([[0.0, float(l2)], [float(l1), 0.0]], dtype=np.float64)
        p = np.array([float(p_f), float(1 - p_f)], dtype=np.float64)
        P1 = np.array([[float(x) for x in r] for r in P1_f], dtype=np.float64)
        P2 = np.array([[float(x) for x in r] for r in P2_f], dtype=np.float64)
        rows, no, o2v = solve_instance_radii(L, p, P1, P2, float(c1_f), float(c2_f), RADII)
        non_opt += no
        o2_viol += o2v
        for j, (V1, _, M, W, _) in enumerate(rows):
            eps_f = Fraction(j, 50)
            v1_ex = float(eval_V(ed1, p_f, eps_f))
            m_ex, w_ex, _ = eval_MWH(ed1, ed2, c1_f, c2_f, p_f, eps_f)
            max_err = max(max_err, abs(V1 - v1_ex), abs(M - float(m_ex)), abs(W - float(w_ex)))
    return max_err, non_opt, o2_viol


def empty_bins():
    return [{"n": 0, "mw_dis": 0, "mh_dis": 0, "ties_mw": 0, "ties_mh": 0} for _ in range(10)]


def finalize_bins(bins: list[dict]) -> dict:
    for b in bins:
        b["mw_dis_frac"] = b["mw_dis"] / b["n"] if b["n"] else 0.0
        b["mh_dis_frac"] = b["mh_dis"] / b["n"] if b["n"] else 0.0
    tot_n = sum(b["n"] for b in bins)
    return {
        "total_pairs": tot_n,
        "overall_mw_dis_frac": sum(b["mw_dis"] for b in bins) / tot_n,
        "overall_mh_dis_frac": sum(b["mh_dis"] for b in bins) / tot_n,
        "max_bin_mw_dis_frac": max(b["mw_dis_frac"] for b in bins),
        "bins": bins,
    }


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    o1_max_err, non_opt, o2_viol = run_o1_k2()
    o3_viols, o3_max_err = 0, 0.0
    bins_k = {3: empty_bins(), 4: empty_bins()}

    for i in range(200):
        K = 3 if i < 150 else 4
        L, p, P1, P2, c1, c2 = rand_instance(random.Random(34400 + i), K)
        rows, no, o2v = solve_instance_radii(L, p, P1, P2, c1, c2, RADII)
        non_opt += no
        o2_viol += o2v
        bins = bins_k[K]
        for j, (V1, V2, M, W, H) in enumerate(rows):
            st = bins[min(9, j // 5)]
            st["n"] += 1
            sM, sW, sH = sgn(M), sgn(W), sgn(H)
            if sM == 0 or sW == 0:
                st["ties_mw"] += 1
            elif sM != sW:
                st["mw_dis"] += 1
            if sM == 0 or sH == 0:
                st["ties_mh"] += 1
            elif sM != sH:
                st["mh_dis"] += 1

        if i < 20:
            P_no = np.ones((K, 1), dtype=np.float64)
            A0, b0, Aeq0, beq0, bnd0, cb0 = build_lp(L, p, P_no)
            prior_t = torch.tensor(p, dtype=torch.float64)
            util_t = torch.tensor(-L, dtype=torch.float64)
            liks_t = [torch.tensor(P1, dtype=torch.float64), torch.tensor(P2, dtype=torch.float64)]
            for j_idx in (0, 5, 10, 20):
                eps = RADII[j_idx]
                V1, V2, _, _, _ = rows[j_idx]
                b0c = b0.copy(); b0c[2 * K] = 2.0 * eps
                r0 = linprog(cb0, A_ub=A0, b_ub=b0c, A_eq=Aeq0, b_eq=beq0, bounds=bnd0, method="highs")
                non_opt += int(r0.status != 0)
                V_no = float(-r0.fun)
                res = robust_evsi(prior_t, likelihood=liks_t, utility=util_t, ambiguity="tv", radius=eps)
                for v_ex, lo, hi in ((V1, float(res["lower"][0]), float(res["upper"][0])),
                                     (V2, float(res["lower"][1]), float(res["upper"][1])),
                                     (V_no, float(res["lower_no"]), float(res["upper_no"]))):
                    err = max(lo - v_ex, v_ex - hi, 0.0)
                    o3_max_err = max(o3_max_err, err)
                    o3_viols += int(err > 1e-9)

    k3, k4 = finalize_bins(bins_k[3]), finalize_bins(bins_k[4])
    bad = (o1_max_err > 1e-9) or (o2_viol > 0) or (non_opt > 0)
    decision = "FAIL" if bad else ("GENERAL" if k3["max_bin_mw_dis_frac"] >= 0.05 else "TWO-STATE-ONLY")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
            "torch": torch.__version__, "scipy": scipy.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"K3": "34400..34549", "K4": "34550..34599", "O1_K2": "35400..35449"},
        "oracles": {
            "O1": o1_max_err <= 1e-9, "O1_max_err": o1_max_err,
            "O2": o2_viol == 0, "O2_violations": o2_viol,
            "O3": o3_viols == 0, "O3_violations": o3_viols, "O3_max_err": o3_max_err,
            "O4": non_opt == 0, "O4_non_optimal": non_opt,
        },
        "decision": decision, "K3": k3, "K4": k4,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} K3_max={k3['max_bin_mw_dis_frac']:.4f} K4_max={k4['max_bin_mw_dis_frac']:.4f} "
          f"o1={o1_max_err:.2e} o2={o2_viol} o3={o3_viols}({o3_max_err:.2e}) o4={non_opt} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
