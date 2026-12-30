"""P8 / L05 probe: amortised Nystrom preconditioning across the swap neighbourhood (#2545)."""
from __future__ import annotations

import importlib.util, json, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
EPS_LIST, ELL_LIST, N_SWAPS, MAX_ITER = (0.5, 0.1), (0, 16, 64, 128, 200), 49, 2000
O4_REF = {("B1", 0.5): 5, ("B1", 0.1): 5, ("B2", 0.5): 5, ("B2", 0.1): 5,
          ("L1", 0.5): 10, ("L1", 0.1): 12, ("L2", 0.5): 63, ("L2", 0.1): 68}


def load_helpers():
    s1 = importlib.util.spec_from_file_location("lr_probe", ROOT / "reports/p8-l05-lowrank-differences/probe.py")
    m1 = importlib.util.module_from_spec(s1); s1.loader.exec_module(m1)
    s2 = importlib.util.spec_from_file_location("so_probe", ROOT / "reports/p8-l05-second-order-swap/probe.py")
    m2 = importlib.util.module_from_spec(s2); s2.loader.exec_module(m2)
    return m1.make_base, m2.block_brackets


def build_nystrom(U_S: torch.Tensor, inv_s2: float, ell: int):
    g = torch.Generator().manual_seed(7000 + ell)
    Omega = torch.linalg.qr(torch.randn(U_S.shape[0], ell, generator=g, dtype=torch.float64)).Q
    Y = inv_s2 * (U_S @ (U_S.T @ Omega))
    nu = 2.2e-16 * float(torch.linalg.norm(Y))
    Y_nu = Y + nu * Omega
    M = Omega.T @ Y_nu; M = 0.5 * (M + M.T)
    C = torch.linalg.cholesky(M).T
    B = torch.linalg.solve_triangular(C.T, Y_nu.T, upper=False).T
    U_hat, Sigma, _ = torch.linalg.svd(B, full_matrices=False)
    Lam = (Sigma.square() - nu).clamp_min(0.0)
    return U_hat, Lam, ((float(Lam[-1]) + 1.0) / (Lam + 1.0) - 1.0).unsqueeze(1)


def apply_pinv(Z: torch.Tensor, precond):
    return Z if precond is None else Z + precond[0] @ (precond[2] * (precond[0].T @ Z))


def o3_pcg_a0(U_S: torch.Tensor, inv_s2: float, v: torch.Tensor, precond) -> tuple[int, float]:
    apply_a0 = lambda z: z + inv_s2 * (U_S @ (U_S.T @ z))
    x, r = torch.zeros_like(v), v.clone()
    z = apply_pinv(r, precond)
    p, rz, v_norm = z.clone(), float((r * z).sum()), float(v.norm())
    for it in range(1, 20):
        Ap = apply_a0(p); pAp = float((p * Ap).sum())
        alpha = rz / pAp if pAp > 0.0 else 0.0
        x, r = x + alpha * p, r - alpha * Ap
        rel = float((v - apply_a0(x)).norm()) / max(v_norm, 1e-300)
        if rel <= 1e-8:
            return it, rel
        z = apply_pinv(r, precond); rz_new = float((r * z).sum())
        p, rz = z + (rz_new / rz if rz > 0.0 else 0.0) * p, rz_new
    return 20, float((v - apply_a0(x)).norm()) / max(v_norm, 1e-300)


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    make_base, block_brackets = load_helpers()
    o1_fail, o2_rows, o3_rows, rows = None, [], {}, []
    thrs = {e: e / 8.0 for e in EPS_LIST}
    min_thr = min(thrs.values())
    pre_wall, pre_cpu = 0.0, 0.0

    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2, scale = U.shape[0], U.shape[1], 1.0 / s2, (1.0 / s2) ** 0.5
        k_sel, q_idx = int(w0.sum()), r_list.index(4)
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        U_S = U[:, sel]
        N0 = inv_s2 * (U_S @ U_S.T)
        lam_max_N0 = float(torch.linalg.eigvalsh(N0).max())
        psi_w = float(torch.linalg.slogdet(torch.eye(n, dtype=torch.float64) + N0).logabsdet)

        swaps = []
        for j in range(1, N_SWAPS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            out_i = sel[torch.randperm(k_sel, generator=g)[:4]]
            in_i = unsel[torch.randperm(m - k_sel, generator=g)[:4]]
            w_m = w0.clone(); w_m[out_i] = 0.0
            w_q = w_m.clone(); w_q[in_i] = 1.0
            U_m, U_q = U[:, torch.nonzero(w_m).flatten()], U[:, torch.nonzero(w_q).flatten()]
            truth = float(torch.linalg.slogdet(torch.eye(n, dtype=torch.float64) + inv_s2 * (U_q @ U_q.T)).logabsdet) - psi_w
            V = torch.cat([U[:, in_i], U[:, out_i]], dim=1) * scale
            swaps.append((j, U_m, V, truth))

        base_mv = {}
        for ell in ELL_LIST:
            precond = None if ell == 0 else build_nystrom(U_S, inv_s2, ell)
            if ell in (16, 64):
                U_h, Lam, coeff = precond
                A_hat = (U_h * Lam.unsqueeze(0)) @ U_h.T
                lmax_diff = float(torch.linalg.eigvalsh(A_hat - N0).max())
                P_inv_d = torch.eye(n, dtype=torch.float64) + (U_h * coeff.squeeze(1).unsqueeze(0)) @ U_h.T
                lmin_pinv = float(torch.linalg.eigvalsh(P_inv_d).min())
                o2_rows.append({"base": bname, "ell": ell, "lmax_diff": lmax_diff, "tol": 1e-9 * lam_max_N0,
                                "lmin_pinv": lmin_pinv, "pass": lmax_diff <= 1e-9 * lam_max_N0 and lmin_pinv > 0.0})
            if bname in ("L1", "L2") and ell == 200:
                it_o3, rel_o3 = o3_pcg_a0(U_S, inv_s2, swaps[0][2][:, :1], precond)
                o3_rows[bname] = {"iters": it_o3, "rel_res": rel_o3, "pass": it_o3 <= 3 and rel_o3 <= 1e-8}

            acc = {e: {"t1": [], "tm": [], "c1": 0, "cm": 0} for e in EPS_LIST}
            pw, pc = 0.0, 0.0
            for j, U_m, V, truth in swaps:
                apply_a = lambda Z, Um=U_m: Z + inv_s2 * (Um @ (Um.T @ Z))
                X, R_cg = torch.zeros_like(V), V.clone()
                tw, tc = time.perf_counter(), time.process_time()
                Z = apply_pinv(R_cg, precond)
                pw += time.perf_counter() - tw; pc += time.process_time() - tc
                P, rz = Z.clone(), (R_cg * Z).sum(dim=0)
                hit = {"t1": {e: None for e in EPS_LIST}, "tm": {e: None for e in EPS_LIST}}

                for t in range(1, MAX_ITER + 1):
                    AP = apply_a(P)
                    pAp = (P * AP).sum(dim=0)
                    alpha = torch.where(pAp > 0.0, rz / pAp.clamp_min(1e-300), 0.0)
                    X, R_cg = X + P * alpha.unsqueeze(0), R_cg - AP * alpha.unsqueeze(0)
                    tw, tc = time.perf_counter(), time.process_time()
                    Z = apply_pinv(R_cg, precond)
                    pw += time.perf_counter() - tw; pc += time.process_time() - tc
                    rz_new = (R_cg * Z).sum(dim=0)
                    P = Z + P * torch.where(rz > 0.0, rz_new / rz.clamp_min(1e-300), 0.0).unsqueeze(0)
                    rz = rz_new

                    AX = apply_a(X); R = V - AX
                    bi, bo = block_brackets(V[:, :4], X[:, :4], AX[:, :4], R[:, :4]), block_brackets(V[:, 4:], X[:, 4:], AX[:, 4:], R[:, 4:])
                    tol = 1e-9 * max(1.0, abs(truth))
                    lo1, hi1, lom, him = bi[0] - bo[1], bi[1] - bo[0], bi[2] - bo[5], bi[5] - bo[2]
                    for kind, (lo, hi) in (("first", (lo1, hi1)), ("struct", (lom, him))):
                        if (truth < lo - tol or truth > hi + tol) and o1_fail is None:
                            o1_fail = {"base": bname, "ell": ell, "j": j, "t": t, "kind": kind, "truth": truth, "bracket": [lo, hi]}
                    if o1_fail is not None:
                        break
                    w1, wm = hi1 - lo1, him - lom
                    for e, thr in thrs.items():
                        if hit["t1"][e] is None and w1 <= thr: hit["t1"][e] = t
                        if hit["tm"][e] is None and wm <= thr: hit["tm"][e] = t
                    if w1 <= min_thr and wm <= min_thr:
                        break
                if o1_fail is not None:
                    break
                for e in EPS_LIST:
                    for tk, ck in (("t1", "c1"), ("tm", "cm")):
                        acc[e][tk].append(MAX_ITER if hit[tk][e] is None else hit[tk][e])
                        acc[e][ck] += int(hit[tk][e] is None)
            pre_wall += pw; pre_cpu += pc
            if o1_fail is not None:
                break
            for e in EPS_LIST:
                for btype, tk, ck in (("first", "t1", "c1"), ("struct", "tm", "cm")):
                    mv = ell + 16 * sum(acc[e][tk])
                    if ell == 0:
                        base_mv[(e, btype)] = mv
                    rows.append({
                        "base": bname, "eps": e, "ell": ell, "bracket": btype,
                        "med_iter": statistics.median(acc[e][tk]), "max_iter": max(acc[e][tk]),
                        "total_matvecs": mv, "ratio_base_over_ell": base_mv[(e, btype)] / mv,
                        "capped": acc[e][ck], "precond_wall_sec": round(pw, 4), "precond_cpu_sec": round(pc, 4),
                    })
            print(f"{bname} ell={ell}: eps=0.5 t1={statistics.median(acc[0.5]['t1']):.1f} tm={statistics.median(acc[0.5]['tm']):.1f} | eps=0.1 t1={statistics.median(acc[0.1]['t1']):.1f} tm={statistics.median(acc[0.1]['tm']):.1f}", flush=True)
        if o1_fail is not None:
            break

    o2_ok = all(r["pass"] for r in o2_rows)
    o3_ok = len(o3_rows) == 2 and all(r["pass"] for r in o3_rows.values())
    o4_diffs = {f"{b}_e{e}": abs(r["med_iter"] - O4_REF[(b, e)])
                for r in rows if r["ell"] == 0 and r["bracket"] == "first" for b, e in [(r["base"], r["eps"])]}
    o4_ok = len(o4_diffs) == 8 and all(d <= 1.0 for d in o4_diffs.values())
    o_ok = (o1_fail is None) and o2_ok and o3_ok and o4_ok
    go_ells = [ell for ell in (16, 64, 128, 200)
               if all(r["total_matvecs"] <= 0.5 * next(b["total_matvecs"] for b in rows if b["base"] == "L2" and b["eps"] == r["eps"] and b["ell"] == 0 and b["bracket"] == "first")
                      for r in rows if r["base"] == "L2" and r["ell"] == ell and r["bracket"] == "first")]
    decision = "FAIL" if not o_ok else ("AMORTISED-GO" if go_ells else "NO-GO")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "precond_wall_sec": round(pre_wall, 4), "precond_cpu_sec": round(pre_cpu, 4),
        "seeds": {"nystrom": "7000 + ell", "swaps": "100000 + 10000*f + 1000*q + j (r=4, j=1..49)"},
        "oracles": {"O1": o1_fail is None, "O1_fail": o1_fail, "O2": o2_ok, "O2_rows": o2_rows,
                    "O3": o3_ok, "O3_rows": o3_rows, "O4": o4_ok, "O4_diffs": o4_diffs},
        "decision": decision, "smallest_go_ell": min(go_ells) if go_ells else None, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} go_ells={go_ells} O1={o1_fail is None} O2={o2_ok} O3={o3_ok} O4={o4_ok} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
