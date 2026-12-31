"""P8 / L04 probe: gate §341 gap-safe screening + screened vs full certified-gap cost (#2540 + A1)."""
from __future__ import annotations

import json, math, platform, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement

ROOT = Path(__file__).resolve().parents[2]
ITER_TOLS, CG_TOLS, MAX_CG = (1e-1, 1e-2, 1e-3, 1e-4, 1e-6), (1e-4, 1e-6, 1e-8), 1000


def dense_eval(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float):
    inv_s2 = 1.0 / (sigma * sigma)
    A = torch.eye(U.shape[0], dtype=torch.float64) + inv_s2 * ((U * w.unsqueeze(0)) @ U.T)
    psi = float(torch.linalg.slogdet(A).logabsdet)
    g = inv_s2 * (U * torch.linalg.solve(A, U)).sum(dim=0)
    return A, psi, g, float(g.topk(k).values.sum() - (g * w).sum())


def screen_341(G: float, l: torch.Tensor, h: torch.Tensor, k: int):
    g_pos = max(0.0, G)
    alpha, beta = max(0.0, 1.0 - math.sqrt(2.0 * g_pos)), 1.0 + g_pos + math.sqrt(g_pos * g_pos + 2.0 * g_pos)
    L, Ub = alpha * l.clamp_min(0.0), beta * h.clamp_min(0.0)
    Z, O = Ub < float(L.topk(k).values[-1]), L > float(Ub.topk(k + 1).values[-1])
    rho = 2.0 * max(1.0 - alpha, beta - 1.0) * float(h.max())
    return Z, O, h < float(l.topk(k).values[-1]) - rho, l > float(h.topk(k + 1).values[-1]) + rho


def a1_repair(w_t: torch.Tensor, Z: torch.Tensor, O: torch.Tensor, k: int):
    dev, F = float(w_t[Z].sum() + (1.0 - w_t[O]).sum()), ~(Z | O)
    q, kp, w_new = int(F.sum()), k - int(O.sum()), w_t.clone()
    w_new[Z], w_new[O] = 0.0, 1.0
    trivial = (q == 0 or kp == 0 or kp == q)
    if q > 0:
        if kp == 0: w_new[F] = 0.0
        elif kp == q: w_new[F] = 1.0
        else:
            v = w_t[F]; s = float(v.sum())
            if s > kp: w_new[F] = v * (kp / s)
            elif s < kp: w_new[F] = v + ((kp - s) / (q - s)) * (1.0 - v)
    ok = (bool((w_new >= 0.0).all()) and bool((w_new <= 1.0).all()) and abs(float(w_new.sum()) - k) <= 1e-12 * k
          and bool((w_new[Z] == 0.0).all()) and bool((w_new[O] == 1.0).all()))
    return w_new, dev, trivial, ok


def gap_from_ax(V: torch.Tensor, X: torch.Tensor, AX: torch.Tensor, w_sub: torch.Tensor,
                kp: int, inv_s2: float, u_norm: torch.Tensor, cap: torch.Tensor) -> float:
    r = V - AX
    r2, ux = r.square().sum(dim=0), (V * X).sum(dim=0)
    rn, q = r2.sqrt(), 2.0 * ux - (X * AX).sum(dim=0)
    l = (inv_s2 * torch.maximum(ux - u_norm * rn, q)).clamp_min(0.0).minimum(cap)
    h = (inv_s2 * torch.minimum(ux + u_norm * rn, q + r2)).clamp_min(0.0).minimum(cap)
    return float(h.topk(kp).values.sum() - (w_sub * l).sum())


def run_cg_cert(U: torch.Tensor, w: torch.Tensor, cols: torch.Tensor, kp: int, sigma: float,
                tau: float, psi_diff: float, psi_star: float):
    inv_s2, w_col, V = 1.0 / (sigma * sigma), w.unsqueeze(1), U[:, cols]
    nc, u2 = int(cols.numel()), V.square().sum(dim=0)
    u_norm, cap, w_sub = u2.sqrt(), inv_s2 * u2, w[cols]
    apply_a = lambda M: M + inv_s2 * (U @ (w_col * (U.T @ M)))
    X, AX, R, P, rr = torch.zeros_like(V), torch.zeros_like(V), V.clone(), V.clone(), u2.clone()
    mv, iters, o4_viols, tol_o4 = 0, 0, 0, 1e-9 * max(1.0, abs(psi_star))
    for it in range(1, MAX_CG + 1):
        active = rr > 1e-300
        if not bool(active.any()): break
        idx = torch.nonzero(active).flatten(); mv += int(idx.numel()); iters = it
        Pa = P[:, idx]; AP = apply_a(Pa); pAp, rra = (Pa * AP).sum(dim=0), rr[idx]
        alpha = torch.where(pAp > 0.0, rra / pAp.clamp_min(1e-300), 0.0)
        X[:, idx] += Pa * alpha.unsqueeze(0); AX[:, idx] += AP * alpha.unsqueeze(0); R[:, idx] -= AP * alpha.unsqueeze(0)
        rr_new = R[:, idx].square().sum(dim=0)
        P[:, idx] = R[:, idx] + Pa * torch.where(rra > 0.0, rr_new / rra.clamp_min(1e-300), 0.0).unsqueeze(0)
        rr[idx] = rr_new
        gap_cur = gap_from_ax(V, X, AX, w_sub, kp, inv_s2, u_norm, cap)
        o4_viols += int(gap_cur < psi_diff - tol_o4)
        if gap_cur <= tau:
            mv += nc
            gap_cur = gap_from_ax(V, X, apply_a(X), w_sub, kp, inv_s2, u_norm, cap)
            o4_viols += int(gap_cur < psi_diff - tol_o4)
            if gap_cur <= tau:
                return {"matvecs": mv, "iters": iters, "gap": gap_cur, "reached": True, "o4_viols": o4_viols}
    mv += nc
    gap_cur = gap_from_ax(V, X, apply_a(X), w_sub, kp, inv_s2, u_norm, cap)
    o4_viols += int(gap_cur < psi_diff - tol_o4)
    return {"matvecs": mv, "iters": iters, "gap": gap_cur, "reached": gap_cur <= tau, "o4_viols": o4_viols}


def oracles_o2_o5():
    b2, w2 = (Fraction(3), Fraction(2), Fraction(1)), (Fraction(9, 10), Fraction(1, 10), Fraction(0))
    A2 = Fraction(1) + sum(wi * bi * bi for wi, bi in zip(w2, b2))
    g2 = tuple(bi * bi / A2 for bi in b2)
    gap2 = max(g2) - sum(gi * wi for gi, wi in zip(g2, w2)); gf2 = float(gap2)
    a2, be2 = 1.0 - math.sqrt(2.0 * gf2), 1.0 + gf2 + math.sqrt(gf2 * gf2 + 2.0 * gf2)
    L2, U2 = [a2 * float(gi) for gi in g2], [be2 * float(gi) for gi in g2]
    o2_ok = (A2 == Fraction(19, 2) and g2 == (Fraction(18, 19), Fraction(8, 19), Fraction(2, 19))
             and gap2 == Fraction(1, 19) and a2 > 2.0 / 3.0 and be2 < 1.5
             and U2[1] < L2[0] and U2[2] < L2[0] and L2[0] > sorted(U2, reverse=True)[1])

    b5 = (Fraction(3), Fraction(2), Fraction(2), Fraction(2), Fraction(1))
    w5 = (Fraction(1), Fraction(1), Fraction(99, 100), Fraction(0), Fraction(1, 100))
    A5 = Fraction(1) + sum(wi * bi * bi for wi, bi in zip(w5, b5))
    g5 = tuple(bi * bi / A5 for bi in b5)
    gap5 = sum(sorted(g5, reverse=True)[:3]) - sum(gi * wi for gi, wi in zip(g5, w5)); gf5 = float(gap5)
    a5, be5 = 1.0 - math.sqrt(2.0 * gf5), 1.0 + gf5 + math.sqrt(gf5 * gf5 + 2.0 * gf5)
    L5, U5 = [a5 * float(gi) for gi in g5], [be5 * float(gi) for gi in g5]
    Lk5, Ukp15 = sorted(L5, reverse=True)[2], sorted(U5, reverse=True)[3]
    O5, Z5 = [i + 1 for i in range(5) if L5[i] > Ukp15], [i + 1 for i in range(5) if U5[i] < Lk5]
    v = [w5[1], w5[2], w5[3]]; s, q, kp = sum(v), 3, 2
    prop = [vi * kp / s for vi in v]
    rep = [vi + (kp - s) * (1 - vi) / (q - s) for vi in v]
    o5_ok = (A5 == Fraction(1797, 100) and gap5 == Fraction(1, 599) and O5 == [1] and Z5 == [5]
             and prop == [Fraction(200, 199), Fraction(198, 199), Fraction(0)]
             and rep == [Fraction(1), Fraction(100, 101), Fraction(1, 101)])
    return {"pass": o2_ok, "A": str(A2), "gap": str(gap2), "alpha": a2, "beta": be2}, {
        "pass": o5_ok, "A": str(A5), "gap": str(gap5), "O": O5, "Z": Z5,
        "prop_rescale": [str(x) for x in prop], "prop_infeasible": any(x > 1 for x in prop),
        "a1_repair": [str(x) for x in rep],
    }


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    o2, o5 = oracles_o2_o5()
    U2 = torch.randn(12, 8, generator=torch.Generator().manual_seed(4041), dtype=torch.float64).T
    G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)
    U3 = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T
    o1_fail, o3_rows, o4_viols, sweep_rows, cert_rows = None, {}, 0, [], {}

    for cname, U, k, sigma in (("S2", U2, 3, 0.5 ** 0.5), ("S3", U3, 10, 1e-2)):
        n, m, inv_s2, K = U.shape[0], U.shape[1], 1.0 / (sigma * sigma), U.T @ U
        w_star = sensor_placement(K, k, sigma=sigma, tol=1e-10)["weights"]
        _, psi_star, _, gap_star = dense_eval(U, w_star, k, sigma)
        assert gap_star <= 1e-9 * max(1.0, abs(psi_star)), f"ref gap {gap_star}"

        best_1e6 = None
        for tol in ITER_TOLS:
            w_t = sensor_placement(K, k, sigma=sigma, tol=tol)["weights"]
            _, _, _, g_ex = dense_eval(U, w_t, k, sigma)
            for ctol in CG_TOLS:
                r = sensor_gap_bound(U, w_t, k, sigma=sigma, cg_tol=ctol)
                Z, O, Za, Oa = screen_341(float(r["gap"]), r["grad_lower"], r["grad_upper"], k)
                for lbl, zm, om in (("mult", Z, O), ("add", Za, Oa)):
                    if (bool((w_star[zm] > 1e-6).any()) or bool((w_star[om] < 1.0 - 1e-6).any())) and o1_fail is None:
                        o1_fail = {"case": cname, "tol": tol, "cg_tol": ctol, "variant": lbl}
                nZ, nO, nZa, nOa = int(Z.sum()), int(O.sum()), int(Za.sum()), int(Oa.sum())
                smv = (int(r["cg_iterations"]) + 1) * m
                sweep_rows.append({"case": cname, "tol": tol, "cg_tol": ctol, "G_exact": g_ex, "G_bar": float(r["gap"]),
                                   "nZ": nZ, "nO": nO, "nF": m - nZ - nO, "nZ_add": nZa, "nO_add": nOa,
                                   "nF_add": m - nZa - nOa, "screen_cg_iters": int(r["cg_iterations"]), "screen_matvecs": smv})
                if tol == 1e-6 and (best_1e6 is None or (nZ + nO) > best_1e6[0]):
                    best_1e6 = (nZ + nO, ctol, w_t, Z, O, smv, float(r["gap"]))

        _, best_ctol, w_1e6, Z, O, screen_mv, screen_gap = best_1e6
        F = ~(Z | O); F_idx, O_idx = torch.nonzero(F).flatten(), torch.nonzero(O).flatten()
        kp, q = k - int(O.sum()), int(F.sum())
        A0 = torch.eye(n, dtype=torch.float64) + (inv_s2 * (U[:, O_idx] @ U[:, O_idx].T) if O_idx.numel() else 0.0)
        ld_A0 = float(torch.linalg.slogdet(A0).logabsdet)
        if q == 0 or kp == 0: psi_red = ld_A0
        elif kp == q: psi_red = float(torch.linalg.slogdet(A0 + inv_s2 * (U[:, F_idx] @ U[:, F_idx].T)).logabsdet)
        else: psi_red = float(sensor_placement(U[:, F_idx].T @ torch.linalg.solve(A0, U[:, F_idx]), kp, sigma=sigma, tol=1e-10)["value"]) + ld_A0
        o3_err = abs(psi_red - psi_star)
        o3_rows[cname] = {"psi_red": psi_red, "psi_star": psi_star, "abs_err": o3_err, "pass": o3_err <= 1e-9 * max(1.0, abs(psi_star))}

        w_tilde, dev, trivial, rep_ok = a1_repair(w_1e6, Z, O, k)
        _, psi_wt, _, g_ex_wt = dense_eval(U, w_tilde, k, sigma)
        tau, psi_diff = 2.0 * g_ex_wt + 1e-8 * max(1.0, abs(psi_wt)), psi_star - psi_wt
        full_res = run_cg_cert(U, w_tilde, torch.arange(m, dtype=torch.int64), k, sigma, tau, psi_diff, psi_star) if rep_ok else None
        red_res = ({"matvecs": 0, "iters": 0, "gap": 0.0, "reached": True, "o4_viols": 0} if trivial
                   else run_cg_cert(U, w_tilde, F_idx, kp, sigma, tau, psi_diff, psi_star)) if rep_ok else None
        if red_res is not None: o4_viols += red_res["o4_viols"]
        ratio = (red_res["matvecs"] / full_res["matvecs"]) if (rep_ok and full_res["matvecs"] > 0) else None
        cert_rows[cname] = {
            "m": m, "k": k, "best_cg_tol": best_ctol, "nZ": int(Z.sum()), "nO": int(O.sum()), "nF": q, "k_prime": kp,
            "pre_repair_dev": dev, "repair_ok": rep_ok, "trivial": trivial, "psi_star": psi_star, "psi_w_tilde": psi_wt,
            "G_exact_w_tilde": g_ex_wt, "tau": tau, "screen_matvecs": screen_mv, "screen_gap": screen_gap,
            "full": full_res, "reduced": red_res, "cond_ratio_red_over_full": ratio,
            "combined_screen_plus_red_matvecs": (screen_mv + red_res["matvecs"]) if rep_ok else None,
        }
        print(f"{cname}: nZ={int(Z.sum())} nO={int(O.sum())} nF={q} dev={dev:.2e} full_mv={full_res['matvecs']} red_mv={red_res['matvecs']} ratio={ratio:.4f} screen_mv={screen_mv}", flush=True)

    o_ok = (o1_fail is None) and o2["pass"] and all(r["pass"] for r in o3_rows.values()) and (o4_viols == 0) and o5["pass"]
    s3_ratio = cert_rows["S3"]["cond_ratio_red_over_full"]
    decision = "FAIL" if not o_ok else ("SCREEN-GO" if (s3_ratio is not None and s3_ratio <= 0.5) else "NO-GO")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"S2": 4041, "S3": 4042},
        "oracles": {"O1": o1_fail is None, "O1_fail": o1_fail, "O2": o2, "O3": all(r["pass"] for r in o3_rows.values()),
                    "O3_rows": o3_rows, "O4": o4_viols == 0, "O4_viols": o4_viols, "O5": o5},
        "decision": decision, "sweep": sweep_rows, "certificate": cert_rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_fail is None} O2={o2['pass']} O3={out['oracles']['O3']} O4={o4_viols==0} O5={o5['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
