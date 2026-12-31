"""P8 / L05 probe: §350 partial-rank Nyström PCG certificate vs measured iterations on L2 (#2592)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
ELL_LIST, N_SWAPS, MAX_ITER, EPS = (0, 16, 64, 128, 200), 49, 2000, 1e-8


def load_helpers():
    s1 = importlib.util.spec_from_file_location("lr_probe", ROOT / "reports/p8-l05-lowrank-differences/probe.py")
    m1 = importlib.util.module_from_spec(s1); s1.loader.exec_module(m1)
    s2 = importlib.util.spec_from_file_location("ap_probe", ROOT / "reports/p8-l05-amortised-precond/probe.py")
    m2 = importlib.util.module_from_spec(s2); s2.loader.exec_module(m2)
    return m1.make_base, m2.build_nystrom


def apply_pinv(Z: torch.Tensor, precond):
    return Z if precond is None else Z + precond[0] @ (precond[1] * (precond[0].T @ Z))


def pcg_energy_iters(U_m: torch.Tensor, inv_s2: float, V: torch.Tensor, X_star: torch.Tensor,
                     e0: torch.Tensor, precond) -> int:
    apply_a = lambda Z: Z + inv_s2 * (U_m @ (U_m.T @ Z))
    X, R = torch.zeros_like(V), V.clone()
    Z = apply_pinv(R, precond)
    P, rz = Z.clone(), (R * Z).sum(dim=0)
    for t in range(1, MAX_ITER + 1):
        AP = apply_a(P)
        pAp = (P * AP).sum(dim=0)
        alpha = torch.where(pAp > 0.0, rz / pAp.clamp_min(1e-300), 0.0)
        X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
        D = X - X_star
        e_t = (D * apply_a(D)).sum(dim=0).clamp_min(0.0).sqrt()
        if bool((e_t <= EPS * e0).all()):
            return t
        Z = apply_pinv(R, precond)
        rz_new = (R * Z).sum(dim=0)
        P = Z + P * torch.where(rz > 0.0, rz_new / rz.clamp_min(1e-300), 0.0).unsqueeze(0)
        rz = rz_new
    return MAX_ITER


def cluster_distinct(vals: list[float], tol: float) -> list[float]:
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return out


def j_unprecond(kappa: float) -> int:
    if kappa <= 1.0:
        return 1
    sk = math.sqrt(kappa)
    return math.ceil(math.log(2.0 / EPS) / math.log((sk + 1.0) / (sk - 1.0)))


def cert_350b(ev: torch.Tensor, lam_ell: float, lam_1: float, n: int) -> dict:
    alpha, beta = 1.0, 1.0 + lam_ell
    lo_raw = [float(x) for x in ev if float(x) < alpha - 1e-10 * alpha]
    hi_raw = [float(x) for x in ev if float(x) > beta + 1e-10 * beta]
    L = cluster_distinct(lo_raw, 1e-10 * beta)
    H = cluster_distinct(hi_raw, 1e-10 * beta)
    h = len(L) + len(H)
    F = 1.0
    for v in L:
        F *= max(1.0, beta / max(v, 1e-300) - 1.0)
    if beta <= alpha + 1e-15:
        q = 0.0
        k_cert = min(n, h + 1)
        k_nof = min(n, h + 1)
        k_apr = min(n, 4 + 1)
    else:
        sb = math.sqrt(beta / alpha)
        q = (sb - 1.0) / (sb + 1.0)
        denom = math.log(1.0 / q)
        k_cert = min(n, h + math.ceil(math.log(2.0 * F / EPS) / denom))
        k_nof = min(n, h + math.ceil(math.log(2.0 / EPS) / denom))
        k_apr = min(n, 4 + math.ceil(math.log(2.0 * (max(1.0, lam_1) ** 4) / EPS) / denom))
    return {"lo_count": len(lo_raw), "hi_count": len(hi_raw), "h": h, "F": F,
            "log10_F": math.log10(F), "q": q, "K_cert": k_cert, "K_noF": k_nof, "K_apriori": k_apr}


def oracle_o3() -> dict:
    b00, b11 = Fraction(5), Fraction(3)
    m00, m01, m11 = Fraction(2), Fraction(1, 2), Fraction(3, 2)
    tr, det = m00 + m11, m00 * m11 - m01 * m01
    p_l2 = Fraction(b00, b11)
    c00_l2, c11_l2 = b00 / p_l2, b11
    kappa_ratio = c00_l2 / b00
    v_plus, v_minus = (7.0 + math.sqrt(5.0)) / 4.0, (7.0 - math.sqrt(5.0)) / 4.0
    B = torch.tensor([[5.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0],
                      [0.0, 0.0, 2.0, 0.5], [0.0, 0.0, 0.5, 1.5]], dtype=torch.float64)
    P_half_inv = torch.diag(torch.tensor([math.sqrt(3.0 / 5.0), 1.0, 1.0, 1.0], dtype=torch.float64))
    ev2 = torch.linalg.eigvalsh(P_half_inv @ B @ P_half_inv).tolist()
    exp2 = sorted([3.0, 3.0, v_plus, v_minus])
    max_err = max(abs(a - b) for a, b in zip(ev2, exp2))
    ok = (tr == Fraction(7, 2) and det == Fraction(11, 4) and p_l2 == Fraction(5, 3)
          and c00_l2 == Fraction(3) and c11_l2 == Fraction(3) and kappa_ratio == Fraction(3, 5)
          and max_err <= 1e-14)
    return {"pass": ok, "tr_M": str(tr), "det_M": str(det), "P2_00": str(p_l2),
            "kappa_ratio": str(kappa_ratio), "eig_max_err": max_err}


def orders_agree(ref: list[float], cand: list[float]) -> bool:
    for i in range(len(ref)):
        for j in range(i + 1, len(ref)):
            if (ref[i] < ref[j] and cand[i] > cand[j]) or (ref[i] > ref[j] and cand[i] < cand[j]):
                return False
    return True


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    make_base, build_nystrom = load_helpers()
    o3 = oracle_o3()
    U, w0, s2, r_list = make_base("L2")
    n, m, inv_s2, scale = U.shape[0], U.shape[1], 1.0 / s2, (1.0 / s2) ** 0.5
    f_idx, k_sel, q_idx = 3, int(w0.sum()), r_list.index(4)
    sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
    U_S = U[:, sel]
    N0 = inv_s2 * (U_S @ U_S.T)
    A0 = torch.eye(n, dtype=torch.float64) + N0
    evals, evecs = torch.linalg.eigh(0.5 * (N0 + N0.T))
    lam_desc, V_desc = evals.flip(0).clamp_min(0.0), evecs.flip(1)
    lam_1 = float(lam_desc[0])

    swaps = []
    for j in range(1, N_SWAPS + 1):
        g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
        out_i = sel[torch.randperm(k_sel, generator=g)[:4]]
        in_i = unsel[torch.randperm(m - k_sel, generator=g)[:4]]
        w_m = w0.clone(); w_m[out_i] = 0.0
        U_m = U[:, torch.nonzero(w_m).flatten()]
        W = U[:, out_i] * scale
        A_j = 0.5 * ((A0 - W @ W.T) + (A0 - W @ W.T).T)
        V = torch.cat([U[:, in_i], U[:, out_i]], dim=1) * scale
        X_star = torch.linalg.solve(A_j, V)
        e0 = (X_star * V).sum(dim=0).clamp_min(0.0).sqrt()
        swaps.append((j, U_m, A_j, V, X_star, e0))

    rows, o1_excess, o1_fail, o2_fail = [], [], [], []
    for ell in ELL_LIST:
        if ell == 0:
            prec_e = prec_r = None
            lam_ell, V_l, c_half = 0.0, None, None
        else:
            V_l, lam_l = V_desc[:, :ell], lam_desc[:ell]
            lam_ell = float(lam_l[-1])
            prec_e = (V_l, ((lam_ell + 1.0) / (lam_l + 1.0) - 1.0).unsqueeze(1))
            c_half = (torch.sqrt((lam_ell + 1.0) / (lam_l + 1.0)) - 1.0)
            Uh, _, c_r = build_nystrom(U_S, inv_s2, ell)
            prec_r = (Uh, c_r)

        it_e, it_r, kc_l, kn_l, ka_l, lf_l, rat_l = [], [], [], [], [], [], []
        for j, U_m, A_j, V, X_star, e0 in swaps:
            te = pcg_energy_iters(U_m, inv_s2, V, X_star, e0, prec_e)
            tr = te if ell == 0 else pcg_energy_iters(U_m, inv_s2, V, X_star, e0, prec_r)
            if ell == 0:
                ev_a = torch.linalg.eigvalsh(A_j)
                kc = min(n, j_unprecond(float(ev_a[-1] / ev_a[0])))
                info = {"lo_count": 0, "hi_count": 0, "h": 0, "log10_F": 0.0, "K_cert": kc, "K_noF": kc, "K_apriori": kc}
            else:
                AV = A_j @ V_l
                T = A_j + (AV * c_half.unsqueeze(0)) @ V_l.T
                C = T + (V_l * c_half.unsqueeze(0)) @ (V_l.T @ T)
                ev_c = torch.linalg.eigvalsh(0.5 * (C + C.T))
                info = cert_350b(ev_c, lam_ell, lam_1, n)
                if info["lo_count"] > 4 or info["hi_count"] > 0:
                    o2_fail.append({"ell": ell, "j": j, "lo": info["lo_count"], "hi": info["hi_count"]})
            ex = te - info["K_cert"]
            if ex > 3:
                o1_fail.append({"ell": ell, "j": j, "measured": te, "K_cert": info["K_cert"], "excess": ex})
            elif ex > 0:
                o1_excess.append({"ell": ell, "j": j, "measured": te, "K_cert": info["K_cert"], "excess": ex})
            it_e.append(te); it_r.append(tr); kc_l.append(info["K_cert"]); kn_l.append(info["K_noF"])
            ka_l.append(info["K_apriori"]); lf_l.append(info["log10_F"]); rat_l.append(info["K_cert"] / te)

        row = {
            "ell": ell, "lam_ell": lam_ell,
            "med_E": statistics.median(it_e), "max_E": max(it_e),
            "med_R": statistics.median(it_r), "max_R": max(it_r),
            "med_K_cert": statistics.median(kc_l), "max_K_cert": max(kc_l),
            "med_K_noF": statistics.median(kn_l), "max_K_noF": max(kn_l),
            "med_K_apriori": statistics.median(ka_l), "max_K_apriori": max(ka_l),
            "med_log10_F": statistics.median(lf_l), "max_log10_F": max(lf_l),
            "med_ratio": statistics.median(rat_l), "max_ratio": max(rat_l),
        }
        rows.append(row)
        print(f"ell={ell:3d}: E={row['med_E']:5.1f} R={row['med_R']:5.1f} K={row['med_K_cert']:5.1f} noF={row['med_K_noF']:5.1f} apr={row['med_K_apriori']:6.1f} log10F={row['med_log10_F']:6.2f} rat={row['med_ratio']:.2f}", flush=True)

    o1_ok, o2_ok, o3_ok = (len(o1_fail) == 0), (len(o2_fail) == 0), o3["pass"]
    med_e = [r["med_E"] for r in rows]
    med_r = [r["med_R"] for r in rows]
    med_k = [r["med_K_cert"] for r in rows]
    med_nf = [r["med_K_noF"] for r in rows]
    ord_k, ord_nf, ord_er = orders_agree(med_e, med_k), orders_agree(med_e, med_nf), orders_agree(med_e, med_r)
    ratio_ok = all(r["med_ratio"] <= 10.0 for r in rows)
    if not (o1_ok and o2_ok and o3_ok):
        decision = "FAIL"
    elif ord_k and (not ord_nf) and ratio_ok:
        decision = "CERT-PREDICTIVE"
    elif ord_k:
        decision = "CERT-ORDER-ONLY"
    else:
        decision = "CERT-LOOSE"
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"nystrom": "7000 + ell", "swaps": "100000 + 10000*3 + 1000*q + j (r=4, j=1..49)"},
        "lam_1": lam_1, "oracles": {"O1": o1_ok, "O1_excess_le3": o1_excess, "O1_fail": o1_fail, "O2": o2_ok, "O2_fail": o2_fail, "O3": o3},
        "order_K_cert_matches_E": ord_k, "order_K_noF_matches_E": ord_nf, "order_E_matches_R": ord_er,
        "all_med_ratio_le10": ratio_ok, "decision": decision, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} ord_k={ord_k} ord_nf={ord_nf} ord_er={ord_er} rat_ok={ratio_ok} O1={o1_ok}({len(o1_excess)}) O2={o2_ok} O3={o3_ok} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
