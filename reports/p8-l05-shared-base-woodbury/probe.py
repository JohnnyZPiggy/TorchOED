"""P8 / L05 probe: shared-base Woodbury swap brackets (§348) vs per-swap §338 (#2575)."""
from __future__ import annotations

import importlib.util, json, platform, statistics, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
EPS_LIST, N_SWAPS, MAX_ITER = (0.5, 0.1), 49, 2000


def load_make_base():
    spec = importlib.util.spec_from_file_location("so_probe", ROOT / "reports/p8-l05-second-order-swap/probe.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.load_make_base()


def schur_f(T_vv: torch.Tensor, T_vw: torch.Tensor, T_ww: torch.Tensor) -> torch.Tensor:
    I = torch.eye(T_ww.shape[0], dtype=torch.float64)
    F = T_vv + T_vw @ torch.linalg.solve(I - T_ww, T_vw.T)
    return 0.5 * (F + F.T)


def block_bracket_348(L_vv, L_vw, L_ww, U_vv, U_vw, U_ww, EtE_blk) -> tuple[float, float, float, str | None]:
    r = U_ww.shape[0]
    I_r = torch.eye(r, dtype=torch.float64)
    b = 1.0 - float(torch.linalg.eigvalsh(U_ww)[-1])
    if b <= 0.0:
        return float("-inf"), float("inf"), b, None
    FU, FL = schur_f(U_vv, U_vw, U_ww), schur_f(L_vv, L_vw, L_ww)
    ev_fu = torch.linalg.eigvalsh(FU)
    u = float(torch.log((1.0 + ev_fu).clamp_min(1e-300)).sum())
    ev_fl1 = torch.linalg.eigvalsh(I_r + FL)
    l1 = float(torch.log(ev_fl1).sum()) if float(ev_fl1[0]) > 0.0 else 0.0
    e, B = float(torch.trace(EtE_blk)), float(torch.linalg.svdvals(U_vw)[0])
    a = e * (1.0 + ((B + e) ** 2) / (b * b))
    l2 = float(torch.log(1.0 + (ev_fu - a).clamp_min(0.0)).sum())
    q, l3 = e * (1.0 + 1.0 / b), float("-inf")
    if q < 1.0:
        J_U = torch.cat([I_r, torch.linalg.solve(I_r - U_ww, U_vw.T)], dim=0)
        D = J_U.T @ EtE_blk @ J_U; D = 0.5 * (D + D.T)
        ev_m, V_m = torch.linalg.eigh(I_r + FU)
        inv_s = (V_m * ev_m.clamp_min(1e-300).rsqrt().unsqueeze(0)) @ V_m.T
        ev_s = torch.linalg.eigvalsh(0.5 * ((I_r - inv_s @ D @ inv_s) + (I_r - inv_s @ D @ inv_s).T))
        if float(ev_s[0]) > 0.0:
            l3 = u + float(torch.log(ev_s).sum())
    best_k, best_l = max((("i", l1), ("ii", l2), ("iii", l3)), key=lambda kv: kv[1])
    return best_l, u, b, best_k


def oracle_o3() -> dict:
    f_val = lambda tvv, tvw, tww: tvv + tvw * tvw / (1 - tww)
    FL1 = f_val(Fraction(1, 2), Fraction(1, 2), Fraction(3, 8))
    FG1 = f_val(Fraction(1, 2), Fraction(1, 2), Fraction(1, 2))
    FU1 = f_val(Fraction(1, 2), Fraction(1, 2), Fraction(5, 8))
    FL2, FU2_dom = f_val(Fraction(-4), Fraction(1, 2), Fraction(1, 2)), f_val(Fraction(5), Fraction(1, 2), Fraction(1, 2))
    ok = (FL1 == Fraction(9, 10) and FG1 == Fraction(1) and FU1 == Fraction(7, 6)
          and FL2 == Fraction(-7, 2) and (1 + FL2) <= 0 and FU2_dom == Fraction(11, 2))
    return {"pass": ok, "F_L": str(FL1), "F_Gamma": str(FG1), "F_U": str(FU1), "F_L_domain": str(FL2), "F_U_domain": str(FU2_dom)}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    make_base = load_make_base()
    ref_map = {(r["base"], r["eps"]): r for r in json.loads(
        (ROOT / "reports/p8-l05-second-order-swap/results.json").read_text(encoding="utf-8"))["rows"]}
    o3 = oracle_o3()
    o1_max_err, o1_fail, o2_max_err = 0.0, None, 0.0
    base_rows, per_swap_out, margin_limited_swaps = [], {}, []

    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2, scale = U.shape[0], U.shape[1], 1.0 / s2, (1.0 / s2) ** 0.5
        k_sel, q_idx = int(w0.sum()), r_list.index(4)
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        U_S = U[:, sel]
        A0 = torch.eye(n, dtype=torch.float64) + inv_s2 * (U_S @ U_S.T)
        L_A0 = torch.linalg.cholesky(A0)
        swaps, col_set = [], set()
        for j in range(1, N_SWAPS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            out_i = sel[torch.randperm(k_sel, generator=g)[:4]].tolist()
            in_i = unsel[torch.randperm(m - k_sel, generator=g)[:4]].tolist()
            swaps.append((j, out_i, in_i)); col_set.update(out_i); col_set.update(in_i)
        P_cols = sorted(col_set); p = len(P_cols); pos = {c: idx for idx, c in enumerate(P_cols)}
        Z = U[:, P_cols] * scale
        X_ex = torch.cholesky_solve(Z, L_A0)
        Gamma_all = 0.5 * (Z.T @ X_ex + X_ex.T @ Z)

        swap_meta = []
        for j, out_i, in_i in swaps:
            ii, io = torch.tensor([pos[c] for c in in_i]), torch.tensor([pos[c] for c in out_i])
            W_j, V_j = U[:, out_i] * scale, U[:, in_i] * scale
            A_j = A0 - W_j @ W_j.T
            L_Aj = torch.linalg.cholesky(0.5 * (A_j + A_j.T))
            G_in, G_out = V_j.T @ torch.cholesky_solve(V_j, L_Aj), W_j.T @ torch.cholesky_solve(W_j, L_Aj)
            t_in = float(torch.linalg.slogdet(torch.eye(4, dtype=torch.float64) + G_in).logabsdet)
            t_out = float(torch.linalg.slogdet(torch.eye(4, dtype=torch.float64) + G_out).logabsdet)
            exact_lev = float(torch.linalg.eigvalsh(Gamma_all[io][:, io])[-1])
            if j == 1:
                F_in = schur_f(Gamma_all[ii][:, ii], Gamma_all[ii][:, io], Gamma_all[io][:, io])
                F_out = schur_f(Gamma_all[io][:, io], Gamma_all[io][:, io], Gamma_all[io][:, io])
                o2_max_err = max(o2_max_err, float((F_in - G_in).abs().max()) / max(1.0, float(G_in.abs().max())),
                                 float((F_out - G_out).abs().max()) / max(1.0, float(G_out.abs().max())))
            swap_meta.append((j, ii, io, t_in, t_out, t_in - t_out, exact_lev))

        apply_a0 = lambda M: M + inv_s2 * (U_S @ (U_S.T @ M))
        X, R_cg, P_dir = torch.zeros_like(Z), Z.clone(), Z.clone()
        rr = R_cg.square().sum(dim=0)
        first_cert, t0_eps, snap, last_b = {e: [None] * N_SWAPS for e in EPS_LIST}, {e: None for e in EPS_LIST}, {}, [float("-inf")] * N_SWAPS

        for t in range(1, MAX_ITER + 1):
            AP = apply_a0(P_dir); pAp = (P_dir * AP).sum(dim=0)
            alpha = torch.where(pAp > 0.0, rr / pAp.clamp_min(1e-300), 0.0)
            X, R_cg = X + P_dir * alpha.unsqueeze(0), R_cg - AP * alpha.unsqueeze(0)
            rr_new = R_cg.square().sum(dim=0)
            P_dir = R_cg + P_dir * torch.where(rr > 0.0, rr_new / rr.clamp_min(1e-300), 0.0).unsqueeze(0)
            rr = rr_new

            AX = apply_a0(X); E = Z - AX; ZtX = Z.T @ X
            C = ZtX + ZtX.T - X.T @ AX; C = 0.5 * (C + C.T)
            EtE = E.T @ E; EtE = 0.5 * (EtE + EtE.T); U_all = C + EtE
            b_t, w_t, act_t = [], [], {"i": 0, "ii": 0, "iii": 0}
            for idx_s, (j, ii, io, t_in, t_out, truth, _) in enumerate(swap_meta):
                ib = torch.cat([ii, io])
                l_in, u_in, b_in, k_in = block_bracket_348(
                    C[ii][:, ii], C[ii][:, io], C[io][:, io], U_all[ii][:, ii], U_all[ii][:, io], U_all[io][:, io], EtE[ib][:, ib])
                Ew = EtE[io][:, io]
                EtE_out = torch.cat([torch.cat([Ew, Ew], dim=1), torch.cat([Ew, Ew], dim=1)], dim=0)
                l_out, u_out, b_out, k_out = block_bracket_348(
                    C[io][:, io], C[io][:, io], C[io][:, io], U_all[io][:, io], U_all[io][:, io], U_all[io][:, io], EtE_out)
                b_val = min(b_in, b_out); last_b[idx_s] = b_val; b_t.append(b_val)
                if b_val > 0.0:
                    act_t[k_in] += 1; act_t[k_out] += 1
                    lo, hi = l_in - u_out, u_in - l_out
                    for val, lo_c, hi_c, tag in ((truth, lo, hi, "diff"), (t_in, l_in, u_in, "in"), (t_out, l_out, u_out, "out")):
                        err = max(lo_c - val, val - hi_c, 0.0); o1_max_err = max(o1_max_err, err)
                        if err > 1e-9 * max(1.0, abs(val)) and o1_fail is None:
                            o1_fail = {"base": bname, "j": j, "t": t, "kind": tag, "truth": val, "bracket": [lo_c, hi_c], "err": err}
                    wid = hi - lo; w_t.append(wid)
                    for e in EPS_LIST:
                        if first_cert[e][idx_s] is None and wid <= e / 8.0:
                            first_cert[e][idx_s] = t
                else:
                    w_t.append(float("inf"))
            if o1_fail is not None:
                break
            for e in EPS_LIST:
                if t0_eps[e] is None and all(v is not None for v in first_cert[e]):
                    t0_eps[e] = t
                    last_swaps = [{"j": swap_meta[i][0], "b": b_t[i]} for i in range(N_SWAPS) if first_cert[e][i] == t]
                    snap[e] = {"b_min": min(b_t), "b_med": statistics.median(b_t), "active": dict(act_t),
                               "last_count": len(last_swaps), "last_swaps": last_swaps, "width_med": statistics.median(w_t)}
            if all(v is not None for v in t0_eps.values()):
                break

        for e in EPS_LIST:
            t0_v, ref = t0_eps[e], ref_map[(bname, e)]
            mv1, t1_med, cens = ref["mv1"], ref["t1_med"], t0_v is None
            mv_sh = None if cens else 2 * p * t0_v
            if cens:
                uncert = [{"j": swap_meta[i][0], "b": last_b[i], "exact_leverage": swap_meta[i][6]}
                          for i in range(N_SWAPS) if first_cert[e][i] is None]
                if bname in ("L1", "L2"):
                    margin_limited_swaps.extend({"base": bname, "eps": e, **u} for u in uncert if u["b"] <= 1e-3)
                diag = {"b_min": min(last_b), "b_med": statistics.median(last_b), "active": None,
                        "last_count": len(uncert), "last_swaps": uncert[:10], "width_med": None}
            else:
                diag = snap[e]
            row = {"base": bname, "eps": e, "p": p, "t0": t0_v, "censored": cens, "mv1": mv1, "mv_shared": mv_sh,
                   "ratio_mv1_mv_shared": None if cens else mv1 / mv_sh, "t1_med": t1_med,
                   "pred_ratio": None if cens else (2 * 4 * N_SWAPS * t1_med) / (p * t0_v), **diag}
            base_rows.append(row)
            print(f"{bname} eps={e}: p={p} t0={t0_v} mv1={mv1} mv_sh={mv_sh} ratio={row['ratio_mv1_mv_shared']} b_min={diag['b_min']:.4f}", flush=True)
        per_swap_out[bname] = [{"j": swap_meta[i][0], "exact_leverage": swap_meta[i][6],
                                "t_cert_0.5": first_cert[0.5][i], "t_cert_0.1": first_cert[0.1][i]} for i in range(N_SWAPS)]

    o_ok = (o1_fail is None) and (o2_max_err <= 1e-9) and o3["pass"]
    l2_rows = [r for r in base_rows if r["base"] == "L2"]
    if not o_ok:
        decision = "FAIL"
    elif len(l2_rows) == 2 and all((not r["censored"]) and r["ratio_mv1_mv_shared"] >= 1.25 for r in l2_rows):
        decision = "SHARED-GO"
    elif margin_limited_swaps:
        decision = "SHARED-MARGIN-LIMITED"
    else:
        decision = "SHARED-NO-GO"
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {"git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
           "seeds": "100000 + 10000*f + 1000*q + j (r=4, j=1..49)",
           "oracles": {"O1": o1_fail is None, "O1_max_err": o1_max_err, "O1_fail": o1_fail,
                       "O2": o2_max_err <= 1e-9, "O2_max_rel_err": o2_max_err, "O3": o3},
           "decision": decision, "margin_limited_swaps": margin_limited_swaps, "rows": base_rows, "per_swap": per_swap_out}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_fail is None} O2={o2_max_err:.2e} O3={o3['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
