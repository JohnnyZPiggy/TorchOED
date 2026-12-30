"""P8 / L05 probe: positive-split capacitance brackets (both blocks >= I) for low-rank log-det differences."""
from __future__ import annotations

import importlib.util
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
LOWRANK_DIR = ROOT / "reports/p8-l05-lowrank-differences"


def _load_lowrank():
    spec = importlib.util.spec_from_file_location("lowrank_probe", LOWRANK_DIR / "probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LOWRANK = _load_lowrank()
make_base = LOWRANK.make_base
cg_solve_batch = LOWRANK.cg_solve_batch
DELTA, EPS_LIST, N_CAND = LOWRANK.DELTA, LOWRANK.EPS_LIST, LOWRANK.N_CAND
TAUS = (1e-3, 1e-5, 1e-7, 1e-9, 1e-11)
TIME_GUARD_R64 = 1200.0  # drop r=64 if wall exceeds 20 min before starting it


def block_bracket(V: torch.Tensor, X: torch.Tensor, rho: torch.Tensor, inv_s2: float) -> tuple[float, float]:
    G_raw = V.T @ X
    G_hat = 0.5 * (G_raw + G_raw.T)
    r = V.shape[1]
    M_hat = torch.eye(r, dtype=torch.float64) + inv_s2 * G_hat
    un = V.norm(dim=0)
    R_mat = torch.maximum(un.unsqueeze(1) * rho.unsqueeze(0), un.unsqueeze(0) * rho.unsqueeze(1))
    eta = inv_s2 * float(R_mat.norm())
    mu = torch.linalg.eigvalsh(M_hat)
    lo = float(torch.log((mu - eta).clamp_min(1.0)).sum())
    hi = float(torch.log(mu + eta).sum())
    return lo, hi


def exact_split_diff(A_m: torch.Tensor, V_in: torch.Tensor, V_out: torch.Tensor, inv_s2: float) -> float:
    r = V_in.shape[1]
    eye_r = torch.eye(r, dtype=torch.float64)
    X = torch.linalg.solve(A_m, torch.cat([V_in, V_out], dim=1))
    G_in = V_in.T @ X[:, :r]
    G_out = V_out.T @ X[:, r:]
    M_in = eye_r + inv_s2 * 0.5 * (G_in + G_in.T)
    M_out = eye_r + inv_s2 * 0.5 * (G_out + G_out.T)
    return float(torch.linalg.slogdet(M_in).logabsdet - torch.linalg.slogdet(M_out).logabsdet)


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    ref_json = json.loads((LOWRANK_DIR / "results.json").read_text(encoding="utf-8"))
    ref_map = {(row["base"], row["r"], row["eps"]): row for row in ref_json["rows"]}

    rows, o1_max_rel, o2_viols, o3_min_eig = [], 0.0, 0, {}
    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2 = U.shape[0], U.shape[1], 1.0 / s2
        k = int(w0.sum())
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        U_S0 = U[:, sel]
        H0 = inv_s2 * (U_S0 @ U_S0.T)
        T0 = float(torch.log1p(torch.linalg.eigvalsh(H0).clamp_min(0.0)).sum())
        eye_n = torch.eye(n, dtype=torch.float64)

        for q_idx, r in enumerate(r_list):
            if r == 64 and (time.perf_counter() - t0) > TIME_GUARD_R64:
                for e in EPS_LIST:
                    ref = ref_map[(bname, r, e)]
                    rows.append({"base": bname, "r": r, "eps": e, "status": "NOT_RUN",
                                 "P_lb": ref["P_lb"], "M_det": None if ref["det"] is None else ref["det"]["M_det"],
                                 "split": None, "rho_split": None, "M_split_over_M_det": None})
                print(f"{bname} r={r:2d} NOT_RUN (wall guard)", flush=True)
                continue

            swaps = []
            for j in range(1, N_CAND):
                g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
                out = sel[torch.randperm(k, generator=g)[:r]]
                inn = unsel[torch.randperm(m - k, generator=g)[:r]]
                swaps.append((inn, out))

            # Precompute exact D_j (dense eigh), U_{S0\out}, O1 (exact dense solve), O3 (small-side Gram j=1)
            D_exact = [0.0]
            U_minus_list, V_pair_list = [], []
            for j, (inn, out) in enumerate(swaps, start=1):
                wj = w0.clone()
                wj[out], wj[inn] = 0.0, 1.0
                Us_j = U[:, torch.nonzero(wj).flatten()]
                Hj = inv_s2 * (Us_j @ Us_j.T)
                Tj = float(torch.log1p(torch.linalg.eigvalsh(Hj).clamp_min(0.0)).sum())
                D_exact.append(Tj - T0)

                w_m = w0.clone()
                w_m[out] = 0.0
                U_m = U[:, torch.nonzero(w_m).flatten()]
                V_in, V_out = U[:, inn], U[:, out]
                U_minus_list.append(U_m)
                V_pair_list.append((V_in, V_out))

                if j == 1:
                    sm_min = 0.0 if U_m.shape[1] == 0 else float(torch.linalg.eigvalsh(U_m.T @ U_m).min())
                    lmin = min(1.0, 1.0 + inv_s2 * sm_min)
                    o3_min_eig[f"{bname}_r{r}"] = lmin
                    assert lmin >= 1.0 - 1e-10, f"O3 fail {bname} r={r}: {lmin}"

                A_m = eye_n + inv_s2 * (U_m @ U_m.T)
                D_ex_split = exact_split_diff(A_m, V_in, V_out, inv_s2)
                rel = abs(D_ex_split - D_exact[j]) / max(1.0, abs(D_exact[j]))
                o1_max_rel = max(o1_max_rel, rel)
                assert rel <= 1e-8, f"O1 fail {bname} r={r} j={j}: rel={rel}"

            # Matrix-free CG over tau schedule
            acc = {e: None for e in EPS_LIST}
            cum_mv, last_max_hw, last_max_rho = 0, None, None
            for tau in TAUS:
                mv_tau = 0
                Ls, Us = [0.0], [0.0]
                max_rho_tau = 0.0
                for j, (U_m, (V_in, V_out)) in enumerate(zip(U_minus_list, V_pair_list), start=1):
                    B_rhs = torch.cat([V_in, V_out], dim=1)
                    X, rho, mv = cg_solve_batch(U_m, inv_s2, B_rhs, tau)
                    mv_tau += mv
                    max_rho_tau = max(max_rho_tau, float(rho.max()))
                    l_in, u_in = block_bracket(V_in, X[:, :r], rho[:r], inv_s2)
                    l_out, u_out = block_bracket(V_out, X[:, r:], rho[r:], inv_s2)
                    Lj, Uj = l_in - u_out, u_in - l_out
                    if D_exact[j] < Lj - 1e-9 or D_exact[j] > Uj + 1e-9:
                        o2_viols += 1
                        raise AssertionError(f"O2 FAIL {bname} r={r} tau={tau} j={j}: D={D_exact[j]} not in [{Lj}, {Uj}]")
                    Ls.append(Lj)
                    Us.append(Uj)
                cum_mv += mv_tau
                max_hw = max(0.5 * (Us[j] - Ls[j]) for j in range(1, N_CAND))
                last_max_hw, last_max_rho = max_hw, max_rho_tau
                mids = [0.5 * (Ls[j] + Us[j]) for j in range(N_CAND)]
                j_hat = max(range(N_CAND), key=lambda j: mids[j])
                cert_reg = max(Us) - Ls[j_hat]
                true_reg = max(D_exact) - D_exact[j_hat]
                for e in EPS_LIST:
                    if acc[e] is None and max_hw <= e / 2.0:
                        acc[e] = {"tau_star": tau, "M_split": mv_tau, "cum_matvecs": cum_mv,
                                  "max_hw": max_hw, "cert_regret": cert_reg, "true_regret": true_reg}
                if all(acc[e] is not None for e in EPS_LIST):
                    break

            for e in EPS_LIST:
                ref = ref_map[(bname, r, e)]
                m_det = None if ref["det"] is None else ref["det"]["M_det"]
                a = acc[e]
                rho_sp = None if a is None else a["M_split"] / ref["P_lb"]
                ratio = None if (a is None or m_det is None) else a["M_split"] / m_det
                rows.append({"base": bname, "r": r, "eps": e, "status": "RUN",
                             "P_lb": ref["P_lb"], "M_det": m_det, "split": a,
                             "rho_split": rho_sp, "M_split_over_M_det": ratio,
                             "final_max_hw": last_max_hw, "final_max_rho": last_max_rho})
            print(f"{bname} r={r:2d} eps=0.5: tau={acc[0.5]['tau_star'] if acc[0.5] else None} "
                  f"eps=0.1: tau={acc[0.1]['tau_star'] if acc[0.1] else None} wall={time.perf_counter()-t0:.1f}s", flush=True)

    # O4: B1 and B2 rows of #2501 that certified are reproduced in decision
    o4_mismatches = []
    for row in rows:
        if row["base"] in ("B1", "B2"):
            ref = ref_map[(row["base"], row["r"], row["eps"])]
            ref_cert = ref["det"] is not None
            sp_cert = row["split"] is not None
            if ref_cert and not sp_cert:
                o4_mismatches.append((row["base"], row["r"], row["eps"]))
    assert not o4_mismatches, f"O4 fail: {o4_mismatches}"

    run_rows = [row for row in rows if row["status"] == "RUN"]
    all_cert = all(row["rho_split"] is not None and row["rho_split"] <= 0.01 for row in run_rows)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "params": {"delta": DELTA, "eps_list": list(EPS_LIST), "N": N_CAND, "taus": list(TAUS),
                   "seeds": ref_json["params"]["seeds"], "residual_line": "reports/p8-l05-lowrank-differences/probe.py:74"},
        "oracles": {"o1_max_rel_err": o1_max_rel, "o2_violations": o2_viols,
                    "o3_min_eig": o3_min_eig, "o4_b1_b2_mismatches": o4_mismatches, "o4_pass": len(o4_mismatches) == 0},
        "decision": "SPLIT-CERTIFIES" if all_cert else "MIXED",
        "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={out['decision']} o1={o1_max_rel:.3e} o2={o2_viols} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
