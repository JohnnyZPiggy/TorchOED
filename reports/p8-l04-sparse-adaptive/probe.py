"""P8 / L04 research probe: safely screened adaptive CG at the sparse integer iterate (stacked on #2491)."""
from __future__ import annotations

import json, math, platform, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement, sensor_round

TAUS, TOLS = (1e-2, 1e-4, 1e-6), tuple(10.0 ** (-p) for p in range(1, 11))


def apply_b(U: torch.Tensor, w_col: torch.Tensor, inv_s2: float, V: torch.Tensor) -> torch.Tensor:
    return V + inv_s2 * (U @ (w_col * (U.T @ V)))


def o1_tol(g: float) -> float:
    return 1e-12 * max(1.0, abs(g))


def bounds_from_x(U: torch.Tensor, inv_s2: float, X: torch.Tensor, BX: torch.Tensor):
    u2 = U.square().sum(dim=0)
    u_norm, cap, R = u2.sqrt(), inv_s2 * u2, U - BX
    r2, ux = R.square().sum(dim=0), (U * X).sum(dim=0)
    r_norm, q = r2.sqrt(), 2.0 * ux - (X * BX).sum(dim=0)
    l_r = (inv_s2 * (ux - u_norm * r_norm)).clamp_min(0.0).minimum(cap)
    h_r = (inv_s2 * (ux + u_norm * r_norm)).clamp_min(0.0).minimum(cap)
    l_q = (inv_s2 * q).clamp_min(0.0).minimum(cap)
    h_q = (inv_s2 * (q + r2)).clamp_min(0.0).minimum(cap)
    return torch.maximum(l_r, l_q), torch.minimum(h_r, h_q)


def exact_fw_gaps(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float):
    inv_s2, K, s = 1.0 / (sigma * sigma), U.T @ U, w.clamp_min(0.0).sqrt()
    B = torch.eye(U.shape[0], dtype=torch.float64) + inv_s2 * (U @ (w.unsqueeze(1) * U.T))
    g_big = inv_s2 * (U * torch.linalg.solve(B, U)).sum(dim=0)
    gw_big = float(g_big.topk(k).values.sum() - (w * g_big).sum())
    Lc = torch.linalg.cholesky(torch.eye(U.shape[1], dtype=torch.float64) + inv_s2 * (s.unsqueeze(1) * K * s.unsqueeze(0)))
    Z = torch.linalg.solve_triangular(Lc, s.unsqueeze(1) * K, upper=False)
    g_sm = inv_s2 * (torch.diagonal(K) - inv_s2 * Z.square().sum(dim=0))
    gw_sm = float(g_sm.topk(k).values.sum() - (w * g_sm).sum())
    return gw_big, gw_sm, g_big


def run_uniform(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float, exact_gap: float, cg_max_iter: int = 1000):
    inv_s2, w_col, u2 = 1.0 / (sigma * sigma), w.unsqueeze(1), U.square().sum(dim=0)
    u_norm, rows, o1_viols, o2_max_diff = u2.sqrt(), [], 0, 0.0
    for t in TOLS:
        X, R, P, rr = torch.zeros_like(U), U.clone(), U.clone(), u2.clone()
        tol_vec, col_iters = t * u_norm, torch.zeros(U.shape[1], dtype=torch.int64)
        active = rr.sqrt() > tol_vec
        for _ in range(cg_max_iter):
            if not bool(active.any()):
                break
            col_iters += active.to(torch.int64)
            AP = apply_b(U, w_col, inv_s2, P)
            pAp = (P * AP).sum(dim=0)
            alpha = torch.where(active & (pAp > 0.0), rr / pAp.clamp_min(1e-300), 0.0)
            X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
            rr_new = R.square().sum(dim=0)
            beta = torch.where(active & (rr > 0.0), rr_new / rr.clamp_min(1e-300), 0.0)
            rr, active = rr_new, rr_new.sqrt() > tol_vec
            P = torch.where(active.unsqueeze(0), R + P * beta.unsqueeze(0), 0.0)
        l, h = bounds_from_x(U, inv_s2, X, apply_b(U, w_col, inv_s2, X))
        gap_int = float(h.topk(k).values.sum() - (w * l).sum())
        lib = sensor_gap_bound(U, w, k, sigma=sigma, cg_tol=t, cg_max_iter=cg_max_iter)
        lib_gap = float(lib["gap"])
        o1_viols += int(lib_gap < exact_gap - o1_tol(exact_gap)) + int(gap_int < exact_gap - o1_tol(exact_gap))
        o2_max_diff = max(o2_max_diff, abs(gap_int - lib_gap))
        rows.append({"tol": t, "matvecs": int(col_iters.sum()), "cg_iters": int(lib["cg_iterations"]),
                     "gap": lib_gap, "excess": lib_gap - exact_gap, "o2_diff": abs(gap_int - lib_gap)})
    return rows, o1_viols, o2_max_diff


def run_adaptive(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float, exact_gap: float,
                 g_exact: torch.Tensor | None = None, max_rounds: int = 10_000):
    m, inv_s2, w_col, u2 = U.shape[1], 1.0 / (sigma * sigma), w.unsqueeze(1), U.square().sum(dim=0)
    X, BX, R, P, rr = torch.zeros_like(U), torch.zeros_like(U), U.clone(), U.clone(), u2.clone()
    col_iters, batch = torch.zeros(m, dtype=torch.int64), math.ceil(m / 10)
    exc_hits = {f"{t:g}": None for t in TAUS}
    o1_viols = o3_viols = rounds = safe_peak = 0
    safe_final = 0

    def step_cols(idx: torch.Tensor):
        Ps = P[:, idx]
        AP = apply_b(U, w_col, inv_s2, Ps)
        pAp, rr_s = (Ps * AP).sum(dim=0), rr[idx]
        alpha = torch.where(pAp > 0.0, rr_s / pAp.clamp_min(1e-300), 0.0)
        X[:, idx] += Ps * alpha.unsqueeze(0)
        BX[:, idx] += AP * alpha.unsqueeze(0)
        R[:, idx] -= AP * alpha.unsqueeze(0)
        rr_new = R[:, idx].square().sum(dim=0)
        beta = torch.where(rr_s > 0.0, rr_new / rr_s.clamp_min(1e-300), 0.0)
        rr[idx], P[:, idx] = rr_new, R[:, idx] + Ps * beta.unsqueeze(0)
        col_iters[idx] += 1

    step_cols(torch.arange(m, dtype=torch.int64))
    for rd in range(max_rounds):
        rounds = rd + 1
        l, h = bounds_from_x(U, inv_s2, X, BX)
        gap, mv = float(h.topk(k).values.sum() - (w * l).sum()), int(col_iters.sum())
        o1_viols += int(gap < exact_gap - o1_tol(exact_gap))
        if g_exact is not None:
            o3_viols += int(bool(((l > g_exact + 1e-12) | (h < g_exact - 1e-12)).any()))
        in_topk = torch.zeros(m, dtype=torch.bool)
        in_topk[h.topk(k).indices] = True
        safe = (w == 0.0) & (~in_topk) & (h < float(l.topk(k).values[-1]))
        safe_final = int(safe.sum())
        safe_peak = max(safe_peak, safe_final)
        for t in TAUS:
            key = f"{t:g}"
            if exc_hits[key] is None and gap - exact_gap <= t:
                exc_hits[key] = {"matvecs": mv, "round": rounds, "gap": gap,
                                 "excess": gap - exact_gap, "safe_frac": safe_final / m}
        if gap - exact_gap <= 1e-6:
            break
        width = (h - l).clamp_min(0.0)
        contrib = torch.where(in_topk, width, 0.0) + w * width
        elig = ((~safe) & (contrib > 0.0) & (rr > 1e-300)).nonzero(as_tuple=False).flatten()
        if elig.numel() == 0:
            break
        step_cols(elig[contrib[elig].topk(min(batch, int(elig.numel()))).indices])

    l_f, h_f = bounds_from_x(U, inv_s2, X, apply_b(U, w_col, inv_s2, X))
    final_gap = float(h_f.topk(k).values.sum() - (w * l_f).sum())
    o1_viols += int(final_gap < exact_gap - o1_tol(exact_gap))
    if g_exact is not None:
        o3_viols += int(bool(((l_f > g_exact + 1e-12) | (h_f < g_exact - 1e-12)).any()))
    return {"rounds": rounds, "total_matvecs": int(col_iters.sum()), "final_gap": final_gap,
            "final_excess": final_gap - exact_gap, "excess_hits": exc_hits, "o1_violations": o1_viols,
            "o3_violations": o3_viols, "safe_peak": safe_peak, "safe_final": safe_final,
            "safe_frac_final": safe_final / m, "safe_frac_peak": safe_peak / m}


def s1_exact_oracle() -> dict:
    U1_int = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]  # 3x4
    w_int = [0, 1, 0, 1]
    B = [[Fraction(1 if r == c else 0) + sum(Fraction(w_int[j] * U1_int[r][j] * U1_int[c][j]) for j in range(4))
          for c in range(3)] for r in range(3)]
    # Exact 3x3 determinant and Gauss-Jordan inverse in Fraction
    det = (B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1])
           - B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0])
           + B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0]))
    aug = [B[r] + [Fraction(1 if r == c else 0) for c in range(3)] for r in range(3)]
    for col in range(3):
        piv = next(r for r in range(col, 3) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        dv = aug[col][col]
        aug[col] = [x / dv for x in aug[col]]
        for r in range(3):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(6)]
    Binv = [row[3:] for row in aug]
    g_frac = [sum(Fraction(U1_int[r][j]) * Binv[r][c] * Fraction(U1_int[c][j]) for r in range(3) for c in range(3)) for j in range(4)]
    g_t = torch.tensor([float(x) for x in g_frac], dtype=torch.float64)
    U1, w1 = torch.tensor(U1_int, dtype=torch.float64), torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    gw_exact = float(sum(sorted(g_frac, reverse=True)[:2]) - sum(w_int[j] * g_frac[j] for j in range(4)))
    adap = run_adaptive(U1, w1, 2, 1.0, gw_exact, g_exact=g_t)
    return {"det_B": str(det), "psi_exact": math.log(float(det)), "g_exact": [str(x) for x in g_frac],
            "exact_gap": gw_exact, "rounds": adap["rounds"], "o1_violations": adap["o1_violations"],
            "o3_violations": adap["o3_violations"], "pass": adap["o1_violations"] == 0 and adap["o3_violations"] == 0}


def first_hit(rows: list[dict], tau: float):
    return next((r for r in rows if r["excess"] <= tau), None)


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    U2 = torch.randn(12, 8, generator=torch.Generator().manual_seed(4041), dtype=torch.float64).T
    G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)
    U3 = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T
    o3_s1 = s1_exact_oracle()
    out_cases, o1_tot, o2_max = {}, o3_s1["o1_violations"], 0.0

    for name, U, k, sigma in (("S2", U2, 3, 0.5 ** 0.5), ("S3", U3, 10, 1e-2)):
        K = U.T @ U
        w_cont = sensor_placement(K, k, sigma=sigma, tol=1e-3)["weights"]
        rd = sensor_round(K, k, sigma=sigma, weights=w_cont)
        subset = [int(x) for x in rd["subset"].tolist()]
        w_int = torch.zeros(U.shape[1], dtype=torch.float64)
        w_int[rd["subset"]] = 1.0
        gw_big, gw_sm, _ = exact_fw_gaps(U, w_int, k, sigma)
        u_rows, u_o1, u_o2 = run_uniform(U, w_int, k, sigma, gw_big)
        adap = run_adaptive(U, w_int, k, sigma, gw_big)
        o1_tot += u_o1 + adap["o1_violations"]
        o2_max = max(o2_max, u_o2)
        ratios = {}
        for tau in TAUS:
            key = f"{tau:g}"
            uh, ah = first_hit(u_rows, tau), adap["excess_hits"][key]
            ratios[key] = {
                "U": None if uh is None else {"tol": uh["tol"], "matvecs": uh["matvecs"], "excess": uh["excess"]},
                "A": ah,
                "A_over_U": (ah["matvecs"] / uh["matvecs"]) if (uh is not None and ah is not None) else None,
            }
        out_cases[name] = {
            "n": int(U.shape[0]), "m": int(U.shape[1]), "k": k, "sigma": sigma,
            "subset_indices": subset, "round_value": float(rd["value"]), "round_start": rd["start"],
            "round_swaps": int(rd["swaps"]), "exact_gap_big": gw_big, "exact_gap_small": gw_sm,
            "exact_gap_diff": gw_sm - gw_big, "uniform": u_rows, "adaptive": adap, "ratios": ratios,
        }

    s3_att = [v for v in out_cases["S3"]["ratios"].values() if v["U"] is not None]
    go = (o1_tot == 0 and o2_max <= 1e-12 and o3_s1["pass"] and len(s3_att) > 0
          and all(v["A_over_U"] is not None and v["A_over_U"] <= 0.5 for v in s3_att))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "oracles": {"O1_violations": o1_tot, "O1": o1_tot == 0, "O2_max_diff": o2_max,
                    "O2": o2_max <= 1e-12, "O3_S1": o3_s1, "O3": o3_s1["pass"]},
        "decision": "GO" if go else "NO-GO", "cases": out_cases,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    r_str = {k: (None if v["A_over_U"] is None else round(v["A_over_U"], 4)) for k, v in out_cases["S3"]["ratios"].items()}
    print(f"Done decision={out['decision']} S3_A/U={r_str} o1={o1_tot} o2={o2_max:.2e} o3={o3_s1['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
