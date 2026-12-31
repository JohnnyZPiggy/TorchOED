"""P8 / L05 probe: exact-rank Nystrom preconditioning inside shared-base §348 swap solve (#2585)."""
from __future__ import annotations

import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
EPS_LIST, N_SWAPS, MAX_ITER = (0.5, 0.1), 49, 2000


def load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_shared_pcg(U_S, inv_s2, Z, swap_meta, precond, block_bracket_348, bname, ell):
    apply_a0 = lambda M: M + inv_s2 * (U_S @ (U_S.T @ M))
    X, R_cg = torch.zeros_like(Z), Z.clone()
    Zp = apply_pinv_fn(R_cg, precond)
    P_dir, rz = Zp.clone(), (R_cg * Zp).sum(dim=0)
    first_cert = {e: [None] * N_SWAPS for e in EPS_LIST}
    t0_eps = {e: None for e in EPS_LIST}
    snap, o1_max_err, o1_fail = {}, 0.0, None

    for t in range(1, MAX_ITER + 1):
        AP = apply_a0(P_dir)
        pAp = (P_dir * AP).sum(dim=0)
        alpha = torch.where(pAp > 0.0, rz / pAp.clamp_min(1e-300), 0.0)
        X = X + P_dir * alpha.unsqueeze(0)
        R_cg = R_cg - AP * alpha.unsqueeze(0)
        Zp = apply_pinv_fn(R_cg, precond)
        rz_new = (R_cg * Zp).sum(dim=0)
        P_dir = Zp + P_dir * torch.where(rz > 0.0, rz_new / rz.clamp_min(1e-300), 0.0).unsqueeze(0)
        rz = rz_new

        AX = apply_a0(X)
        E = Z - AX
        ZtX = Z.T @ X
        C = ZtX + ZtX.T - X.T @ AX
        C = 0.5 * (C + C.T)
        EtE = E.T @ E
        EtE = 0.5 * (EtE + EtE.T)
        U_all = C + EtE

        b_t, w_t = [], []
        for idx_s, (j, ii, io, t_in, t_out, truth) in enumerate(swap_meta):
            ib = torch.cat([ii, io])
            l_in, u_in, b_in, _ = block_bracket_348(
                C[ii][:, ii], C[ii][:, io], C[io][:, io],
                U_all[ii][:, ii], U_all[ii][:, io], U_all[io][:, io], EtE[ib][:, ib],
            )
            Ew = EtE[io][:, io]
            EtE_out = torch.cat([torch.cat([Ew, Ew], dim=1), torch.cat([Ew, Ew], dim=1)], dim=0)
            l_out, u_out, b_out, _ = block_bracket_348(
                C[io][:, io], C[io][:, io], C[io][:, io],
                U_all[io][:, io], U_all[io][:, io], U_all[io][:, io], EtE_out,
            )
            b_val = min(b_in, b_out)
            b_t.append(b_val)
            if b_val > 0.0:
                lo, hi = l_in - u_out, u_in - l_out
                for val, lo_c, hi_c, tag in ((truth, lo, hi, "diff"), (t_in, l_in, u_in, "in"), (t_out, l_out, u_out, "out")):
                    err = max(lo_c - val, val - hi_c, 0.0)
                    o1_max_err = max(o1_max_err, err)
                    if err > 1e-9 * max(1.0, abs(val)) and o1_fail is None:
                        o1_fail = {"base": bname, "ell": ell, "j": j, "t": t, "kind": tag, "truth": val, "bracket": [lo_c, hi_c], "err": err}
                wid = hi - lo
                w_t.append(wid)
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
                snap[e] = {"b_min": min(b_t), "width_med": statistics.median(w_t)}
        if all(v is not None for v in t0_eps.values()):
            break
    return t0_eps, snap, o1_max_err, o1_fail


apply_pinv_fn = None


def main():
    global apply_pinv_fn
    t0, c0 = time.perf_counter(), time.process_time()
    p2581 = load_mod("p2581_probe", "reports/p8-l05-shared-base-woodbury/probe.py")
    p2552 = load_mod("p2552_probe", "reports/p8-l05-amortised-precond/probe.py")
    make_base = p2581.load_make_base()
    block_bracket_348 = p2581.block_bracket_348
    build_nystrom = p2552.build_nystrom
    apply_pinv_fn = p2552.apply_pinv

    ref_2581 = {(r["base"], r["eps"]): r for r in json.loads(
        (ROOT / "reports/p8-l05-shared-base-woodbury/results.json").read_text(encoding="utf-8"))["rows"]}
    ref_2539 = {(r["base"], r["eps"]): r for r in json.loads(
        (ROOT / "reports/p8-l05-second-order-swap/results.json").read_text(encoding="utf-8"))["rows"]}

    o1_max_err, o1_fail, rows, o2_t0 = 0.0, None, [], {}
    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2, scale = U.shape[0], U.shape[1], 1.0 / s2, (1.0 / s2) ** 0.5
        k_sel, q_idx = int(w0.sum()), r_list.index(4)
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        U_S = U[:, sel]
        rank_us = int(torch.linalg.matrix_rank(U_S).item())
        A0 = torch.eye(n, dtype=torch.float64) + inv_s2 * (U_S @ U_S.T)

        swaps, col_set = [], set()
        for j in range(1, N_SWAPS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            out_i = sel[torch.randperm(k_sel, generator=g)[:4]].tolist()
            in_i = unsel[torch.randperm(m - k_sel, generator=g)[:4]].tolist()
            swaps.append((j, out_i, in_i))
            col_set.update(out_i)
            col_set.update(in_i)
        P_cols = sorted(col_set)
        p = len(P_cols)
        pos = {c: idx for idx, c in enumerate(P_cols)}
        Z = U[:, P_cols] * scale

        swap_meta = []
        for j, out_i, in_i in swaps:
            ii, io = torch.tensor([pos[c] for c in in_i]), torch.tensor([pos[c] for c in out_i])
            W_j, V_j = U[:, out_i] * scale, U[:, in_i] * scale
            A_j = A0 - W_j @ W_j.T
            L_Aj = torch.linalg.cholesky(0.5 * (A_j + A_j.T))
            G_in = V_j.T @ torch.cholesky_solve(V_j, L_Aj)
            G_out = W_j.T @ torch.cholesky_solve(W_j, L_Aj)
            t_in = float(torch.linalg.slogdet(torch.eye(4, dtype=torch.float64) + G_in).logabsdet)
            t_out = float(torch.linalg.slogdet(torch.eye(4, dtype=torch.float64) + G_out).logabsdet)
            swap_meta.append((j, ii, io, t_in, t_out, t_in - t_out))

        ell_list = [0, 64, 128, rank_us] if bname == "L2" else [rank_us]
        for ell in ell_list:
            precond = None if ell == 0 else build_nystrom(U_S, inv_s2, ell)
            t0_eps, snap, err_run, fail_run = run_shared_pcg(U_S, inv_s2, Z, swap_meta, precond, block_bracket_348, bname, ell)
            o1_max_err = max(o1_max_err, err_run)
            if fail_run is not None and o1_fail is None:
                o1_fail = fail_run
            if bname == "L2" and ell == 0:
                o2_t0 = {str(e): t0_eps[e] for e in EPS_LIST}
            for e in EPS_LIST:
                t0_v = t0_eps[e]
                cens = t0_v is None
                mv_prec = None if cens else ell + 2 * p * t0_v
                mv_sh = ref_2581[(bname, e)]["mv_shared"]
                mv1 = ref_2539[(bname, e)]["mv1"]
                row = {
                    "base": bname, "rank_U_S": rank_us, "ell": ell, "eps": e, "p": p,
                    "t0": t0_v, "censored": cens, "mv_prec": mv_prec,
                    "mv_shared_2581": mv_sh, "mv1_2539": mv1,
                    "ratio_shared_over_prec": None if cens else mv_sh / mv_prec,
                    "ratio_mv1_over_prec": None if cens else mv1 / mv_prec,
                    "b_min": None if cens else snap[e]["b_min"],
                    "width_med": None if cens else snap[e]["width_med"],
                }
                rows.append(row)
                print(f"{bname} ell={ell} eps={e}: p={p} t0={t0_v} mv_prec={mv_prec} sh/prec={row['ratio_shared_over_prec']} mv1/prec={row['ratio_mv1_over_prec']}", flush=True)

    o2_ref = {str(e): ref_2581[("L2", e)]["t0"] for e in EPS_LIST}
    o2_ok = (o2_t0 == o2_ref)
    o_ok = (o1_fail is None) and o2_ok
    l2_exact = [r for r in rows if r["base"] == "L2" and r["ell"] == r["rank_U_S"]]
    if not o_ok:
        decision = "FAIL"
    elif len(l2_exact) == 2 and all((not r["censored"]) and r["ratio_shared_over_prec"] >= 2.0 for r in l2_exact):
        decision = "SHARED-PREC-GO"
    elif len(l2_exact) == 2 and all((not r["censored"]) and 1.25 <= r["ratio_shared_over_prec"] < 2.0 for r in l2_exact):
        decision = "SHARED-PREC-MARGINAL"
    else:
        decision = "SHARED-PREC-NO-GO"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host,
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"nystrom": "7000 + ell", "swaps": "100000 + 10000*f + 1000*q + j (r=4, j=1..49)"},
        "oracles": {"O1": o1_fail is None, "O1_max_err": o1_max_err, "O1_fail": o1_fail,
                    "O2": o2_ok, "O2_measured": o2_t0, "O2_ref_2581": o2_ref},
        "decision": decision, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_fail is None}({o1_max_err:.2e}) O2={o2_ok}({o2_t0} vs {o2_ref}) wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
