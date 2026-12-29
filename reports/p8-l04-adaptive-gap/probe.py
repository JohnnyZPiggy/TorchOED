"""P8 / L04 research probe: safe adaptive CG allocation for the §198(d) gap certificate."""
from __future__ import annotations
import itertools, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement, sensor_round

TAUS, TOLS = (1e-2, 1e-4, 1e-6), tuple(10.0 ** (-p) for p in range(1, 11))


def apply_b(U: torch.Tensor, w_col: torch.Tensor, inv_s2: float, V: torch.Tensor) -> torch.Tensor:
    return V + inv_s2 * (U @ (w_col * (U.T @ V)))


def bounds_from_x(U: torch.Tensor, inv_s2: float, X: torch.Tensor, BX: torch.Tensor):
    u2 = U.square().sum(dim=0)
    u_norm, cap, R = u2.sqrt(), inv_s2 * u2, U - BX
    r2, ux = R.square().sum(dim=0), (U * X).sum(dim=0)
    r_norm, q = r2.sqrt(), 2.0 * ux - (X * BX).sum(dim=0)
    l_r = (inv_s2 * (ux - u_norm * r_norm)).clamp_min(0.0).minimum(cap)
    h_r = (inv_s2 * (ux + u_norm * r_norm)).clamp_min(0.0).minimum(cap)
    l_q = (inv_s2 * q).clamp_min(0.0).minimum(cap)
    h_q = (inv_s2 * (q + r2)).clamp_min(0.0).minimum(cap)
    return l_r, h_r, l_q, h_q, torch.maximum(l_r, l_q), torch.minimum(h_r, h_q)


def run_uniform(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float, cg_max_iter: int = 1000):
    inv_s2, w_col, u2 = 1.0 / (sigma * sigma), w.unsqueeze(1), U.square().sum(dim=0)
    u_norm, rows = u2.sqrt(), []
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
        l_r, h_r, l_q, h_q, l, h = bounds_from_x(U, inv_s2, X, apply_b(U, w_col, inv_s2, X))
        gap_res = float(h_r.topk(k).values.sum() - (w * l_r).sum())
        gap_int = float(h.topk(k).values.sum() - (w * l).sum())
        lib = sensor_gap_bound(U, w, k, sigma=sigma, cg_tol=t, cg_max_iter=cg_max_iter)
        rows.append({"tol": t, "matvecs": int(col_iters.sum()), "cg_iters": int(col_iters.max()), "gap_res": gap_res,
                     "gap_int": gap_int, "lib_gap": float(lib["gap"]),
                     "o3_rel_err": abs(gap_res - lib["gap"]) / max(abs(lib["gap"]), 1e-30),
                     "l_quad_binds": int((l_q > l_r).sum()), "h_quad_binds": int((h_q < h_r).sum())})
    return rows


def run_adaptive(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float, exact_gap: float,
                 psi_diff: float, psi_w: float, psi_int_star: float | None, max_rounds: int = 10_000):
    m, inv_s2, w_col, u2 = U.shape[1], 1.0 / (sigma * sigma), w.unsqueeze(1), U.square().sum(dim=0)
    X, BX, R, P, rr = torch.zeros_like(U), torch.zeros_like(U), U.clone(), U.clone(), u2.clone()
    col_iters, batch = torch.zeros(m, dtype=torch.int64), math.ceil(m / 10)
    tau_hits, exc_hits = {f"{t:g}": None for t in TAUS}, {f"{t:g}": None for t in TAUS}
    o1_viols = o2_viols = rounds = safe_peak = 0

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
        _, _, _, _, l, h = bounds_from_x(U, inv_s2, X, BX)
        gap, mv = float(h.topk(k).values.sum() - (w * l).sum()), int(col_iters.sum())
        o1_viols += int(gap < psi_diff)
        o2_viols += int(psi_int_star is not None and psi_w + gap < psi_int_star)
        for t in TAUS:
            key = f"{t:g}"
            if tau_hits[key] is None and gap <= t:
                tau_hits[key] = {"matvecs": mv, "round": rounds, "gap": gap}
            if exc_hits[key] is None and gap - exact_gap <= t:
                exc_hits[key] = {"matvecs": mv, "round": rounds, "gap": gap, "excess": gap - exact_gap}
        if gap <= min(TAUS) or gap - exact_gap <= 1e-10:
            break
        in_topk = torch.zeros(m, dtype=torch.bool)
        in_topk[h.topk(k).indices] = True
        safe = (w == 0.0) & (~in_topk) & (h < float(l.topk(k).values[-1]))
        safe_peak = max(safe_peak, int(safe.sum()))
        width = (h - l).clamp_min(0.0)
        contrib = torch.where(in_topk, width, 0.0) + w * width
        elig = ((~safe) & (contrib > 0.0) & (rr > 1e-300)).nonzero(as_tuple=False).flatten()
        if elig.numel() == 0:
            break
        step_cols(elig[contrib[elig].topk(min(batch, int(elig.numel()))).indices])

    l_r, h_r, l_q, h_q, l_f, h_f = bounds_from_x(U, inv_s2, X, apply_b(U, w_col, inv_s2, X))
    final_gap = float(h_f.topk(k).values.sum() - (w * l_f).sum())
    o1_viols += int(final_gap < psi_diff)
    o2_viols += int(psi_int_star is not None and psi_w + final_gap < psi_int_star)
    return {"rounds": rounds, "total_matvecs": int(col_iters.sum()), "final_gap": final_gap,
            "final_gap_res": float(h_r.topk(k).values.sum() - (w * l_r).sum()), "tau_hits": tau_hits,
            "excess_hits": exc_hits, "o1_violations": o1_viols, "o2_violations": o2_viols, "safe_peak": safe_peak,
            "l_quad_binds_final": int((l_q > l_r).sum()), "h_quad_binds_final": int((h_q < h_r).sum()),
            "l_final": l_f, "h_final": h_f}


def eval_case(name: str, U: torch.Tensor, w: torch.Tensor, k: int, sigma: float, psi_star: float | None = None, enum_int: bool = False):
    K, inv_s2, s = U.T @ U, 1.0 / (sigma * sigma), w.clamp_min(0.0).sqrt()
    L_c = torch.linalg.cholesky(torch.eye(U.shape[1], dtype=torch.float64) + inv_s2 * (s.unsqueeze(1) * K * s.unsqueeze(0)))
    psi_w = float(2.0 * torch.diagonal(L_c).log().sum())
    Z = torch.linalg.solve_triangular(L_c, s.unsqueeze(1) * K, upper=False)
    exact_g = inv_s2 * (torch.diagonal(K) - inv_s2 * Z.square().sum(dim=0))
    exact_gap = float(exact_g.topk(k).values.sum() - (w * exact_g).sum())
    if psi_star is None:
        ref = sensor_placement(K, k, sigma=sigma, tol=1e-12, max_iter=50_000)
        psi_star = float(ref["value"] + ref["gap"])
    psi_diff, psi_int_star = psi_star - psi_w, None
    if enum_int:
        Lm, eye_k = K * inv_s2, torch.eye(k, dtype=torch.float64)
        psi_int_star = max(float(torch.linalg.slogdet(eye_k + Lm[list(S)][:, list(S)]).logabsdet)
                           for S in itertools.combinations(range(U.shape[1]), k))
    u_rows = run_uniform(U, w, k, sigma)
    u_o1 = sum(1 for r in u_rows if r["gap_res"] < psi_diff or r["gap_int"] < psi_diff)
    u_o2 = 0 if psi_int_star is None else sum(1 for r in u_rows if psi_w + r["gap_res"] < psi_int_star or psi_w + r["gap_int"] < psi_int_star)
    adap = run_adaptive(U, w, k, sigma, exact_gap, psi_diff, psi_w, psi_int_star)
    rd = sensor_round(K, k, sigma=sigma, weights=w, upper=psi_w + adap["final_gap"])
    o4_err = max(float((adap["l_final"] - torch.tensor([5 / 9, 5 / 9, 5 / 9, 1.0], dtype=torch.float64)).abs().max()),
                 float((adap["h_final"] - torch.tensor([5 / 9, 5 / 9, 5 / 9, 1.0], dtype=torch.float64)).abs().max())) if name == "S1" else None
    return {"n": int(U.shape[0]), "m": int(U.shape[1]), "k": k, "sigma": sigma, "nnz_w": int((w > 0).sum()),
            "psi_w": psi_w, "psi_star": psi_star, "psi_star_minus_psi": psi_diff, "exact_gap": exact_gap,
            "psi_int_star": psi_int_star, "uniform": u_rows,
            "adaptive": {k2: v2 for k2, v2 in adap.items() if k2 not in ("l_final", "h_final")},
            "round_value": float(rd["value"]), "round_loss": float(rd["loss"]),
            "o1_violations": u_o1 + adap["o1_violations"], "o2_violations": u_o2 + adap["o2_violations"],
            "o3_max_rel_err": max(r["o3_rel_err"] for r in u_rows), "o4_max_err": o4_err}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    U1 = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=torch.float64).T
    U2 = torch.randn(12, 8, generator=torch.Generator().manual_seed(4041), dtype=torch.float64).T
    G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)
    U3 = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T
    cases = {
        "S1": eval_case("S1", U1, torch.full((4,), 0.5, dtype=torch.float64), 2, 1.0, math.log(208.0 / 27.0), True),
        "S2": eval_case("S2", U2, sensor_placement(U2.T @ U2, 3, sigma=0.5 ** 0.5, tol=1e-3)["weights"], 3, 0.5 ** 0.5, enum_int=True),
        "S3": eval_case("S3", U3, sensor_placement(U3.T @ U3, 10, sigma=1e-2, tol=1e-3)["weights"], 10, 1e-2),
    }
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    lines = ["{", f'  "git_sha": {json.dumps(sha)},', f'  "host": {json.dumps(host)},',
             f'  "wall_sec": {round(time.perf_counter() - t0, 4)},', f'  "cpu_sec": {round(time.process_time() - c0, 4)},', '  "cases": {']
    for i, (cname, cval) in enumerate(cases.items()):
        lines.append(f'    {json.dumps(cname)}: {json.dumps(cval)}' + ("," if i + 1 < len(cases) else ""))
    Path(__file__).with_name("results.json").write_text("\n".join(lines + ["  }", "}"]) + "\n", encoding="utf-8")
    print(f"Done in wall={round(time.perf_counter() - t0, 4)}s cpu={round(time.process_time() - c0, 4)}s")


if __name__ == "__main__":
    main()
