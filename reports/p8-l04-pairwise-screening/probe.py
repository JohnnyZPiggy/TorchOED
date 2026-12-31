"""P8 / L04 probe: gate §346 joint pairwise gap-safe screening (exact & interval) on S2/S3 (#2569)."""
from __future__ import annotations

import importlib.util, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement

ROOT = Path(__file__).resolve().parents[2]


def load_p2553():
    spec = importlib.util.spec_from_file_location("p2553_probe", ROOT / "reports/p8-l04-gap-safe-screening/probe.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def cg_solve_gap(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float, cg_tol: float, cg_max_iter: int = 1000):
    inv_s2, w_col = 1.0 / (sigma * sigma), w.unsqueeze(1)
    X, R = torch.zeros_like(U), U.clone()
    P, u2 = R.clone(), U.square().sum(dim=0)
    u_norm, rr = u2.sqrt(), u2.clone()
    tol_vec = float(cg_tol) * u_norm
    active, cg_iters = rr.sqrt() > tol_vec, 0
    for it in range(cg_max_iter):
        if not bool(active.any()): break
        AP = P + inv_s2 * (U @ (w_col * (U.T @ P)))
        pAp = (P * AP).sum(dim=0)
        alpha = torch.where(active & (pAp > 0.0), rr / pAp.clamp_min(1e-300), 0.0)
        X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
        rr_new = R.square().sum(dim=0)
        beta = torch.where(active & (rr > 0.0), rr_new / rr.clamp_min(1e-300), 0.0)
        rr, active = rr_new, rr_new.sqrt() > tol_vec
        P = torch.where(active.unsqueeze(0), R + P * beta.unsqueeze(0), 0.0)
        cg_iters = it + 1
    AX = X + inv_s2 * (U @ (w_col * (U.T @ X)))
    E = U - AX
    r2, ux, cap = E.square().sum(dim=0), (U * X).sum(dim=0), inv_s2 * u2
    rn, q = r2.sqrt(), 2.0 * ux - (X * AX).sum(dim=0)
    gl = (inv_s2 * torch.maximum(ux - u_norm * rn, q)).clamp_min(0.0).minimum(cap)
    gu = (inv_s2 * torch.minimum(ux + u_norm * rn, q + r2)).clamp_min(0.0).minimum(cap)
    gap = float(gu.topk(k).values.sum() - (w * gl).sum())
    return X, AX, E, gap, gl, gu, cg_iters


def pairwise_from_box(p_lo: torch.Tensor, p_hi: torch.Tensor, h_lo: torch.Tensor, h_hi: torch.Tensor, G: float, k: int):
    m = p_lo.shape[0]
    d_max = p_hi[:, None] - p_lo[None, :]
    h2_min = torch.where((h_lo <= 0.0) & (h_hi >= 0.0), 0.0, torch.minimum(h_lo.square(), h_hi.square()))
    P_max = (p_hi[:, None] * p_hi[None, :] - h2_min).clamp_min(0.0)
    neg_d = d_max < 0.0
    s = torch.sqrt((d_max.square() + 4.0 * P_max).clamp_min(0.0))
    # For d_max < 0: R = (s - d_max)^2 / (4 * P_max) when P_max > 0, else +inf.
    R = torch.where(P_max > 0.0, (s - d_max).square() / (4.0 * P_max.clamp_min(1e-300)), float("inf"))
    thresh = torch.where(torch.isfinite(R), torch.log(((R + 1.0).square() / (4.0 * R.clamp_min(1.0))).clamp_min(1.0)), float("inf"))
    neg = neg_d & (G < thresh)
    neg.fill_diagonal_(False)
    Z = neg.sum(dim=1) >= k
    O = neg.sum(dim=0) >= (m - k)
    return Z, O


def phi_scalar(t: torch.Tensor) -> torch.Tensor:
    return t - 1.0 - torch.log(t)


def phi_bounds(G: float, n: int) -> tuple[float, float]:
    if G <= 0.0: return 1.0, 1.0
    lo, hi = 1e-12, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (mid - 1.0 - math.log(mid)) > G: lo = mid
        else: hi = mid
    t_lo = lo
    lo, hi = 1.0, max(2.0, float(n))
    while (hi - 1.0 - math.log(hi)) <= G and hi < float(n): hi = min(float(n), hi * 2.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (mid - 1.0 - math.log(mid)) <= G: lo = mid
        else: hi = mid
    return t_lo, min(hi, float(n) - 1e-12 if n > 2 else 2.0)


def oracle_o3_grid(Gamma: torch.Tensor, G: float, n: int) -> dict:
    m = Gamma.shape[0]
    t_lo, t_hi = phi_bounds(G, n)
    grid = torch.exp(torch.linspace(math.log(t_lo), math.log(t_hi), 801, dtype=torch.float64))
    X, Y = torch.meshgrid(grid, grid, indexing="ij")
    if n > 2:
        feas = (X + Y) < float(n) - 1e-12
        z = torch.clamp((float(n) - X - Y) / float(n - 2), max=1.0).clamp_min(1e-300)
        feas = feas & ((phi_scalar(X) + phi_scalar(Y) + (n - 2) * phi_scalar(z)) <= G + 1e-15)
    else:
        feas = ((X + Y) <= 2.0 + 1e-15) & ((phi_scalar(X) + phi_scalar(Y)) <= G + 1e-15)
    fx, fy = X[feas], Y[feas]
    # Also include corner x + y = n for n == 2 (for n > 2, z = 0 is infeasible).
    if n == 2:
        xc = torch.linspace(t_lo, min(t_hi, 2.0 - t_lo), 801, dtype=torch.float64)
        yc = 2.0 - xc
        fc = (phi_scalar(xc) + phi_scalar(yc)) <= G + 1e-15
        fx, fy = torch.cat([fx, xc[fc]]), torch.cat([fy, yc[fc]])

    checked, mismatches, near_thresh, neg_cf, neg_grid = 0, 0, 0, 0, 0
    for i in range(m):
        for j in range(m):
            if i == j or checked >= 50: continue
            p, q, h = float(Gamma[i, i]), float(Gamma[j, j]), float(Gamma[i, j])
            s = math.sqrt(max(0.0, (p + q) ** 2 - 4.0 * h * h))
            a, b = 0.5 * (p - q + s), 0.5 * (s - (p - q))
            if b <= a: cf_neg, thresh = False, 0.0
            elif a <= 1e-15: cf_neg, thresh = True, float("inf")
            else:
                R = b / a
                thresh = math.log((R + 1.0) ** 2 / (4.0 * R))
                cf_neg = G < thresh
            g_max = float((a * fx - b * fy).max().item()) if fx.numel() > 0 else 0.0
            g_neg = g_max < 0.0
            neg_cf += int(cf_neg); neg_grid += int(g_neg); checked += 1
            if cf_neg != g_neg:
                if abs(G - thresh) <= 1e-6: near_thresh += 1
                else: mismatches += 1
    return {"pass": (checked == 50 and mismatches == 0), "checked": checked, "mismatches": mismatches,
            "near_thresh_ignored": near_thresh, "neg_closed_form": neg_cf, "neg_grid": neg_grid}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2553 = load_p2553()
    U2 = torch.randn(12, 8, generator=torch.Generator().manual_seed(4041), dtype=torch.float64).T
    G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)
    U3 = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T
    rows, o1_fail, o2_fail, o3_res, max_gap_diff = [], None, None, None, 0.0

    for cname, U, k, sigma in (("S2", U2, 3, 0.5 ** 0.5), ("S3", U3, 10, 1e-2)):
        n, m, K = U.shape[0], U.shape[1], U.T @ U
        w_star = sensor_placement(K, k, sigma=sigma, tol=1e-10)["weights"]
        for tol in p2553.ITER_TOLS:
            w_t = sensor_placement(K, k, sigma=sigma, tol=tol)["weights"]
            A, _, _, g_ex = p2553.dense_eval(U, w_t, k, sigma)
            Gamma = U.T @ torch.linalg.solve(A, U)
            g_diag = Gamma.diag()
            for ctol in p2553.CG_TOLS:
                X, AX, E, G_bar, gl, gu, cg_it = cg_solve_gap(U, w_t, k, sigma, ctol)
                r_lib = sensor_gap_bound(U, w_t, k, sigma=sigma, cg_tol=ctol)
                max_gap_diff = max(max_gap_diff, abs(G_bar - float(r_lib["gap"])))
                Z341, O341, _, _ = p2553.screen_341(G_bar, gl, gu, k)

                ta = time.perf_counter()
                ZA, OA = pairwise_from_box(g_diag, g_diag, Gamma, Gamma, G_bar, k)
                t_a = round(time.perf_counter() - ta, 6)

                tb = time.perf_counter()
                C = U.T @ X + X.T @ U - X.T @ AX
                en = E.norm(dim=0)
                c_diag, outer_e = C.diag(), en[:, None] * en[None, :]
                ZB, OB = pairwise_from_box(c_diag, c_diag + en.square(), C - outer_e, C + outer_e, G_bar, k)
                t_b = round(time.perf_counter() - tb, 6)

                for lbl, zm, om in (("341", Z341, O341), ("A", ZA, OA), ("B", ZB, OB)):
                    if (bool((w_star[zm] > 1e-6).any()) or bool((w_star[om] < 1.0 - 1e-6).any())) and o1_fail is None:
                        o1_fail = {"case": cname, "tol": tol, "cg_tol": ctol, "rule": lbl}
                if (bool((Z341 & ~ZA).any()) or bool((O341 & ~OA).any()) or bool((ZB & ~ZA).any()) or bool((OB & ~OA).any())) and o2_fail is None:
                    o2_fail = {"case": cname, "tol": tol, "cg_tol": ctol}
                if cname == "S2" and tol == 1e-2 and ctol == 1e-6 and o3_res is None:
                    o3_res = oracle_o3_grid(Gamma, G_bar, n)

                rows.append({"case": cname, "tol": tol, "cg_tol": ctol, "G_exact": g_ex, "G_bar": G_bar, "cg_iters": cg_it,
                             "nZ_341": int(Z341.sum()), "nO_341": int(O341.sum()),
                             "nZ_A": int(ZA.sum()), "nO_A": int(OA.sum()), "wall_A_s": t_a,
                             "nZ_B": int(ZB.sum()), "nO_B": int(OB.sum()), "wall_B_s": t_b})

    s3_rows = [r for r in rows if r["case"] == "S3"]
    max_s3_A = max(r["nZ_A"] + r["nO_A"] for r in s3_rows)
    max_s3_B = max(r["nZ_B"] + r["nO_B"] for r in s3_rows)
    o_ok = (o1_fail is None) and (o2_fail is None) and bool(o3_res["pass"])
    decision = "FAIL" if not o_ok else ("PAIRWISE-GO" if max_s3_B >= 30 else ("INTERVAL-LIMITED" if max_s3_A >= 30 else "PAIRWISE-NO-GO"))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"S2": 4041, "S3": 4042}, "max_gap_diff_vs_lib": max_gap_diff,
        "oracles": {"O1": o1_fail is None, "O1_fail": o1_fail, "O2": o2_fail is None, "O2_fail": o2_fail, "O3": o3_res},
        "max_s3_fixes_A": max_s3_A, "max_s3_fixes_B": max_s3_B, "decision": decision, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} max_S3_A={max_s3_A} max_S3_B={max_s3_B} O1={o1_fail is None} O2={o2_fail is None} O3={o3_res['pass']}({o3_res['neg_closed_form']}/{o3_res['checked']}) gap_diff={max_gap_diff:.2e} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
