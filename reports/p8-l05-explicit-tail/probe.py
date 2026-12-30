"""P8 / L05 probe: §335 weighted Frobenius bound and explicit common-probe regret counts vs §228 and #2501."""
from __future__ import annotations

from fractions import Fraction
import importlib.util
import itertools
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PAIRED_DIR = ROOT / "reports/p8-l05-paired-differences"
LOWRANK_DIR = ROOT / "reports/p8-l05-lowrank-differences"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PAIRED = _load("paired_probe", PAIRED_DIR / "probe.py")
LOWRANK = _load("lowrank_probe", LOWRANK_DIR / "probe.py")
DELTA, EPS_LIST, N_CAND = 0.05, (0.5, 0.1), 50


def woodbury_G(U_sel: torch.Tensor, L_chol: torch.Tensor, B: torch.Tensor, inv_s2: float) -> torch.Tensor:
    # P = I + inv_s2 * U_sel @ U_sel.T, L_chol = cholesky(I_k + inv_s2 * U_sel.T @ U_sel)
    VtB = math.sqrt(inv_s2) * (U_sel.T @ B)
    Y = torch.linalg.solve_triangular(L_chol, VtB, upper=False)
    return B.T @ B - Y.T @ Y


def check_o3_exact():
    # §335(e): Delta = [[1, 1/2], [1/2, -1]], tr = 0, ||Delta^o||_F^2 = 1/2
    Delta = ((Fraction(1), Fraction(1, 2)), (Fraction(1, 2), Fraction(-1)))
    tr_val = Delta[0][0] + Delta[1][1]
    off_f2 = Delta[0][1] ** 2 + Delta[1][0] ** 2
    vecs = list(itertools.product((Fraction(-1), Fraction(1)), repeat=2))
    qvals = [sum(z[i] * Delta[i][j] * z[j] for i in range(2) for j in range(2)) for z in vecs]
    s1 = {v: Fraction(qvals.count(v), len(qvals)) for v in sorted(set(qvals))}
    s2_vals = [(a + b) / 2 for a in qvals for b in qvals]
    s2 = {v: Fraction(s2_vals.count(v), len(s2_vals)) for v in sorted(set(s2_vals))}
    assert tr_val == 0 and off_f2 == Fraction(1, 2)
    assert s1 == {Fraction(-1): Fraction(1, 2), Fraction(1): Fraction(1, 2)}
    assert s2 == {Fraction(-1): Fraction(1, 4), Fraction(0): Fraction(1, 2), Fraction(1): Fraction(1, 4)}
    # (b)/(c): P = diag(4, 1), Q = I, B = (1, 0)^T, J = (3)
    Gp, Gq, J = Fraction(1, 4), Fraction(1), Fraction(3)
    tr_val_bc = J * Gp * J * Gq
    assert tr_val_bc == Fraction(9, 4)
    return {"pass": True, "s1": {str(k): str(v) for k, v in s1.items()},
            "s2": {str(k): str(v) for k, v in s2.items()}, "tr_JGpJGq": str(tr_val_bc)}


def anytime_k_star(A: float, L: float) -> tuple[int, int]:
    k = 0
    while (1 << k) < A * (L + math.log((k + 1) * (k + 2))):
        k += 1
    return k, 1 << k


def eval_family(U: torch.Tensor, ws: list[torch.Tensor], inv_s2: float, check_dense: bool):
    n = U.shape[0]
    col_n2 = U.square().sum(dim=0)
    w0 = ws[0]
    sel0 = torch.nonzero(w0).flatten()
    U0 = U[:, sel0]
    H0 = inv_s2 * (U0 @ U0.T)
    ev0, V0 = torch.linalg.eigh(H0)
    lv0 = torch.log1p(ev0.clamp_min(0.0))
    T0 = float(lv0.sum())
    A0 = (V0 * lv0.unsqueeze(0)) @ V0.T
    P0_mhalf = (V0 * (1.0 + ev0.clamp_min(0.0)).rsqrt().unsqueeze(0)) @ V0.T if check_dense else None
    L0 = torch.linalg.cholesky(torch.eye(U0.shape[1], dtype=torch.float64) + inv_s2 * (U0.T @ U0))

    max_A_frob2 = float(lv0.square().sum())
    T_max = T0
    lam_list = [float(inv_s2 * (w0 * col_n2).sum())]
    F_list, C_list, D_frob_list, D_off_list, D_op_list, S_list = [], [], [], [], [], []
    o1_min_ratio, o2_max_rel = float("inf"), 0.0

    for wj in ws[1:]:
        selj = torch.nonzero(wj).flatten()
        Uj = U[:, selj]
        Hj = inv_s2 * (Uj @ Uj.T)
        evj, Vj = torch.linalg.eigh(Hj)
        lvj = torch.log1p(evj.clamp_min(0.0))
        Tj = float(lvj.sum())
        Aj = (Vj * lvj.unsqueeze(0)) @ Vj.T
        T_max = max(T_max, Tj)
        max_A_frob2 = max(max_A_frob2, float(lvj.square().sum()))
        lam_list.append(float(inv_s2 * (wj * col_n2).sum()))

        Del = Aj - A0
        df2 = float(Del.square().sum())
        df = math.sqrt(max(0.0, df2))
        doff = math.sqrt(max(0.0, df2 - float(Del.diagonal().square().sum())))
        dop = float(torch.linalg.eigvalsh(Del).abs().max())
        D_frob_list.append(df)
        D_off_list.append(doff)
        D_op_list.append(dop)
        S_list.append(PAIRED.small_side_diff_frob(U, wj, w0, inv_s2))

        d = wj - w0
        idx = torch.nonzero(d != 0).flatten()
        B = math.sqrt(inv_s2) * U[:, idx]
        J_diag = d[idx]
        Lj = torch.linalg.cholesky(torch.eye(Uj.shape[1], dtype=torch.float64) + inv_s2 * (Uj.T @ Uj))
        # P = I + H_j, Q = I + H_0
        G_P = woodbury_G(Uj, Lj, B, inv_s2)
        G_Q = woodbury_G(U0, L0, B, inv_s2)
        JG_P = J_diag.unsqueeze(1) * G_P
        JG_Q = J_diag.unsqueeze(1) * G_Q
        Fj = math.sqrt(max(0.0, float((JG_P * JG_Q.T).sum())))
        Mj = float(torch.linalg.eigvals(J_diag.unsqueeze(1) * (B.T @ B)).abs().max())
        F_list.append(Fj)
        C_list.append(min(Fj, 2.0 * Mj))

        if df > 0.0:
            ratio = Fj / df
            o1_min_ratio = min(o1_min_ratio, ratio)
            assert Fj >= df * (1.0 - 1e-9), f"O1 FAIL: F_j={Fj} < ||Delta_j||_F={df}"
        if check_dense:
            Pj_mhalf = (Vj * (1.0 + evj.clamp_min(0.0)).rsqrt().unsqueeze(0)) @ Vj.T
            Fj_dense = float((Pj_mhalf @ (Hj - H0) @ P0_mhalf).norm())
            rel = abs(Fj - Fj_dense) / max(1e-30, Fj_dense)
            o2_max_rel = max(o2_max_rel, rel)
            assert rel <= 1e-8, f"O2 FAIL: F_woodbury={Fj} vs F_dense={Fj_dense} rel={rel}"

    F_t, D_t, S_t = torch.tensor(F_list), torch.tensor(D_frob_list), torch.tensor(S_list)
    ratios = F_t / D_t
    old_ratios = S_t / D_t
    F_max, C_max = max(F_list), max(C_list)
    F_or = max(D_off_list)
    C_or = max(min(doff, 2.0 * dop) for doff, dop in zip(D_off_list, D_op_list))
    max_D_frob2 = max(x * x for x in D_frob_list)
    max_S2 = max(x * x for x in S_list)
    L_val = math.log(2.0 * (N_CAND - 1) / DELTA)

    by_eps = {}
    for eps in EPS_LIST:
        A_val = 32.0 * F_max * F_max / (eps * eps) + 16.0 * C_max / eps
        s_335 = max(1, math.ceil(A_val * L_val))
        A_or = 32.0 * F_or * F_or / (eps * eps) + 16.0 * C_or / eps
        s_335_or = max(1, math.ceil(A_or * L_val))
        k_star, two_k_star = anytime_k_star(A_val, L_val)
        s_cheb = math.ceil(8.0 * N_CAND * max_A_frob2 / (DELTA * eps * eps))
        eta = eps / (2.0 * T_max)
        s_bern = max(1, math.ceil((16.0 + 4.0 * eta) * math.log(2.0 * N_CAND / DELTA) / (eta * eta)))
        s_pair_or = math.ceil(8.0 * (N_CAND - 1) * max_D_frob2 / (DELTA * eps * eps))
        s_pair_surr = math.ceil(8.0 * (N_CAND - 1) * max_S2 / (DELTA * eps * eps))
        by_eps[str(eps)] = {
            "eps": eps, "s_335": s_335, "s_335_oracle": s_335_or,
            "k_star": k_star, "two_k_star": two_k_star,
            "s_union_cheb": s_cheb, "s_union_bern": s_bern,
            "s_pair_oracle": s_pair_or, "s_pair_surr": s_pair_surr,
        }
    return {
        "F_over_Delta_median": float(ratios.median()), "F_over_Delta_max": float(ratios.max()),
        "old_S_over_Delta_median": float(old_ratios.median()),
        "F_max": F_max, "C_max": C_max, "o1_min_ratio": o1_min_ratio,
        "o2_max_rel": o2_max_rel if check_dense else None, "by_eps": by_eps,
    }


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    o3 = check_o3_exact()
    paired_ref = json.loads((PAIRED_DIR / "results.json").read_text(encoding="utf-8"))
    lowrank_ref = json.loads((LOWRANK_DIR / "results.json").read_text(encoding="utf-8"))
    lr_map = {(r["base"], r["r"], r["eps"]): r for r in lowrank_ref["rows"]}

    fam_rows, o4_diffs = {}, {}
    for fname in ("B1", "B1s", "B2", "B2s"):
        U, ws, sigma = PAIRED.make_family(fname)
        res = eval_family(U, ws, 1.0 / (sigma * sigma), check_dense=True)
        fam_rows[fname] = res
        o4_diffs[fname] = {}
        for eps in EPS_LIST:
            cur, ref = res["by_eps"][str(eps)], paired_ref["families"][fname]["by_eps"][str(eps)]
            o4_diffs[fname][str(eps)] = {k: cur[k] - ref[k] for k in ("s_union_cheb", "s_union_bern", "s_pair_oracle")}
        print(f"Family {fname:3s}: med(F/D)={res['F_over_Delta_median']:.3f} old={res['old_S_over_Delta_median']:.1f}", flush=True)

    swap_rows = []
    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = LOWRANK.make_base(bname)
        m, inv_s2, k = U.shape[1], 1.0 / s2, int(w0.sum())
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        for q_idx, r in enumerate(r_list):
            ws = [w0]
            for j in range(1, N_CAND):
                g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
                out = sel[torch.randperm(k, generator=g)[:r]]
                inn = unsel[torch.randperm(m - k, generator=g)[:r]]
                wj = w0.clone()
                wj[out], wj[inn] = 0.0, 1.0
                ws.append(wj)
            res = eval_family(U, ws, inv_s2, check_dense=(bname in ("B1", "B2")))
            for eps in EPS_LIST:
                lr = lr_map[(bname, r, eps)]
                m_det = None if lr["det"] is None else lr["det"]["M_det"]
                row = {"base": bname, "r": r, "eps": eps, "M_det": m_det,
                       "F_over_Delta_median": res["F_over_Delta_median"], "F_over_Delta_max": res["F_over_Delta_max"],
                       "old_S_over_Delta_median": res["old_S_over_Delta_median"],
                       "o1_min_ratio": res["o1_min_ratio"], "o2_max_rel": res["o2_max_rel"],
                       **res["by_eps"][str(eps)]}
                swap_rows.append(row)
            print(f"Swap {bname} r={r:2d}: med(F/D)={res['F_over_Delta_median']:.3f} s_335(0.5)={res['by_eps']['0.5']['s_335']} wall={time.perf_counter()-t0:.1f}s", flush=True)

    cert_rows = [r for r in swap_rows if r["M_det"] is not None]
    comp = all(r["s_335"] <= 0.1 * min(r["s_union_cheb"], r["s_union_bern"]) for r in swap_rows) and all(r["s_335"] <= r["M_det"] for r in cert_rows)
    dom = all(r["s_335"] > r["M_det"] for r in cert_rows)
    decision = "PROBES-COMPETITIVE" if comp else ("PROBES-DOMINATED" if dom else "MIXED")

    o1_min = min([r["o1_min_ratio"] for r in fam_rows.values()] + [r["o1_min_ratio"] for r in swap_rows])
    o2_max = max([r["o2_max_rel"] for r in fam_rows.values()] + [r["o2_max_rel"] for r in swap_rows if r["o2_max_rel"] is not None])
    o4_exact = all(v == 0 for f in o4_diffs.values() for e in f.values() for v in e.values())
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "params": {"delta": DELTA, "eps_list": list(EPS_LIST), "N": N_CAND, "P_Q_convention": "P = I + H_j, Q = I + H_0",
                   "seeds": {"paired": paired_ref["params"]["seeds"], "lowrank": lowrank_ref["params"]["seeds"]}},
        "oracles": {"o1_min_F_over_Delta": o1_min, "o1_pass": o1_min >= 1.0 - 1e-9,
                    "o2_max_rel_err": o2_max, "o2_pass": o2_max <= 1e-8,
                    "o3": o3, "o4_diffs": o4_diffs, "o4_exact_match": o4_exact},
        "decision": decision, "families": fam_rows, "swap_rows": swap_rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} o1_min={o1_min:.6f} o2_max={o2_max:.3e} o4={o4_exact} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
