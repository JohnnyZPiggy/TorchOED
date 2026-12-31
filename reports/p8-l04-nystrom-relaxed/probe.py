"""P8 / L04 probe: Nystrom preconditioning of the §198(d) gap at dense relaxed S3 (#2554)."""
from __future__ import annotations

import importlib.util, json, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_placement

ROOT = Path(__file__).resolve().parents[2]
MAX_ITER = 1000
O2_REF_GAP1E2, O2_REF_EXC1E6 = 167705, 241374


def load_adaptive_gap():
    spec = importlib.util.spec_from_file_location("ag_probe", ROOT / "reports/p8-l04-adaptive-gap/probe.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.apply_b, mod.bounds_from_x, mod.TOLS


def build_nystrom(U: torch.Tensor, w_col: torch.Tensor, inv_s2: float, ell: int):
    g = torch.Generator().manual_seed(7000 + ell)
    Omega = torch.linalg.qr(torch.randn(U.shape[0], ell, generator=g, dtype=torch.float64)).Q
    Y = inv_s2 * (U @ (w_col * (U.T @ Omega)))
    nu = 2.2e-16 * float(torch.linalg.norm(Y))
    Y_nu = Y + nu * Omega
    M = Omega.T @ Y_nu; M = 0.5 * (M + M.T)
    C = torch.linalg.cholesky(M).T
    B_mat = torch.linalg.solve_triangular(C.T, Y_nu.T, upper=False).T
    U_hat, Sigma, _ = torch.linalg.svd(B_mat, full_matrices=False)
    Lam = (Sigma.square() - nu).clamp_min(0.0)
    lam_ell = float(Lam[-1])
    coeff = ((lam_ell + 1.0) / (Lam + 1.0) - 1.0).unsqueeze(1)
    coeff_half = (((lam_ell + 1.0) / (Lam + 1.0)).sqrt() - 1.0).unsqueeze(1)
    return U_hat, Lam, coeff, coeff_half


def apply_pinv(Z: torch.Tensor, precond):
    return Z if precond is None else Z + precond[0] @ (precond[2] * (precond[0].T @ Z))


def iter_hist(col_iters: torch.Tensor, u_norm: torch.Tensor) -> dict:
    ci = col_iters.to(torch.float64)
    q = torch.quantile(ci, torch.tensor([0.0, 0.25, 0.5, 0.75, 0.9, 1.0], dtype=torch.float64)).tolist()
    top_idx = u_norm.topk(min(10, u_norm.numel())).indices
    bot_idx = (-u_norm).topk(min(10, u_norm.numel())).indices
    return {
        "min": int(q[0]), "p25": round(q[1], 1), "median": round(q[2], 1),
        "p75": round(q[3], 1), "p90": round(q[4], 1), "max": int(q[5]),
        "top10_u_norm_mean_iters": round(float(ci[top_idx].mean()), 2),
        "bot10_u_norm_mean_iters": round(float(ci[bot_idx].mean()), 2),
    }


def eval_case(name: str, U: torch.Tensor, w: torch.Tensor, k: int, sigma: float,
              ells: tuple[int, ...], apply_b, bounds_from_x, tols):
    n, m, inv_s2, w_col = U.shape[0], U.shape[1], 1.0 / (sigma * sigma), w.unsqueeze(1)
    u_norm = U.square().sum(dim=0).sqrt()
    N = inv_s2 * (U * w.unsqueeze(0)) @ U.T; N = 0.5 * (N + N.T)
    B = torch.eye(n, dtype=torch.float64) + N
    exact_g = inv_s2 * (U * torch.linalg.solve(B, U)).sum(dim=0)
    exact_gap = float(exact_g.topk(k).values.sum() - (w * exact_g).sum())
    ev_N = torch.linalg.eigvalsh(N).clamp_min(0.0)
    d_eff_1 = float((ev_N / (ev_N + 1.0)).sum())
    ev_B = torch.linalg.eigvalsh(B)
    kappa_B = float(ev_B[-1] / ev_B[0])

    rows, o1_fail, o3a_rows, o3b_rows = [], None, {}, {}
    for ell in ells:
        tw0, tc0 = time.perf_counter(), time.process_time()
        precond = None if ell == 0 else build_nystrom(U, w_col, inv_s2, ell)
        build_w, build_c = time.perf_counter() - tw0, time.process_time() - tc0

        if precond is None:
            lam_min_pinv, kappa_cong = 1.0, kappa_B
        else:
            U_h, _, coeff, coeff_half = precond
            eye = torch.eye(n, dtype=torch.float64)
            P_inv = eye + (U_h * coeff.squeeze(1).unsqueeze(0)) @ U_h.T
            lam_min_pinv = float(torch.linalg.eigvalsh(0.5 * (P_inv + P_inv.T))[0])
            P_half = eye + (U_h * coeff_half.squeeze(1).unsqueeze(0)) @ U_h.T
            S_mat = P_half @ B @ P_half; S_mat = 0.5 * (S_mat + S_mat.T)
            ev_S = torch.linalg.eigvalsh(S_mat)
            kappa_cong = float(ev_S[-1] / ev_S[0])

        if name == "S3" and ell in (10, 40):
            o3a_rows[str(ell)] = {"lam_min_pinv": lam_min_pinv, "pass": lam_min_pinv > 0.0}
            o3b_rows[str(ell)] = {"kappa_cong": kappa_cong, "kappa_B": kappa_B, "pass": kappa_cong <= kappa_B}
            if lam_min_pinv <= 0.0:
                break

        tol_rows, pw, pc = [], build_w, build_c
        targets = {"gap_1e-2": None, "exc_1e-4": None, "exc_1e-6": None}
        for t in tols:
            X, R = torch.zeros_like(U), U.clone()
            tw, tc = time.perf_counter(), time.process_time()
            Z = apply_pinv(R, precond)
            pw += time.perf_counter() - tw; pc += time.process_time() - tc
            P, rz = Z.clone(), (R * Z).sum(dim=0)
            tol_vec, col_iters = t * u_norm, torch.zeros(m, dtype=torch.int64)
            active = R.square().sum(dim=0).sqrt() > tol_vec
            for _ in range(MAX_ITER):
                if not bool(active.any()):
                    break
                col_iters += active.to(torch.int64)
                AP = apply_b(U, w_col, inv_s2, P)
                pAp = (P * AP).sum(dim=0)
                alpha = torch.where(active & (pAp > 0.0), rz / pAp.clamp_min(1e-300), 0.0)
                X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
                active = R.square().sum(dim=0).sqrt() > tol_vec
                if not bool(active.any()):
                    break
                tw, tc = time.perf_counter(), time.process_time()
                Z = apply_pinv(R, precond)
                pw += time.perf_counter() - tw; pc += time.process_time() - tc
                rz_new = (R * Z).sum(dim=0)
                beta = torch.where(active & (rz > 0.0), rz_new / rz.clamp_min(1e-300), 0.0)
                rz = rz_new
                P = torch.where(active.unsqueeze(0), Z + P * beta.unsqueeze(0), 0.0)

            _, _, _, _, l, h = bounds_from_x(U, inv_s2, X, apply_b(U, w_col, inv_s2, X))
            gap_int = float(h.topk(k).values.sum() - (w * l).sum())
            exc = gap_int - exact_gap
            cg_mv = int(col_iters.sum())
            tot_mv = cg_mv + ell + m
            g_tol = 1e-9 * exact_g.abs().clamp_min(1.0)
            if gap_int < exact_gap - 1e-9 * max(1.0, abs(exact_gap)) or bool(((exact_g < l - g_tol) | (exact_g > h + g_tol)).any()):
                o1_fail = {"case": name, "ell": ell, "tol": t, "gap_int": gap_int, "exact_gap": exact_gap}
                break
            rec = {"tol": t, "cg_matvecs": cg_mv, "total_matvecs": tot_mv, "max_iter": int(col_iters.max()),
                   "gap_int": gap_int, "excess": exc, "hist": iter_hist(col_iters, u_norm)}
            tol_rows.append(rec)
            for key, ok in (("gap_1e-2", gap_int <= 1e-2), ("exc_1e-4", exc <= 1e-4), ("exc_1e-6", exc <= 1e-6)):
                if ok and (targets[key] is None or tot_mv < targets[key]["total_matvecs"]):
                    targets[key] = rec
        if o1_fail is not None:
            break
        rows.append({"ell": ell, "lam_min_pinv": lam_min_pinv, "kappa_cong": kappa_cong,
                     "build_wall_sec": round(build_w, 4), "build_cpu_sec": round(build_c, 4),
                     "precond_wall_sec": round(pw, 4), "precond_cpu_sec": round(pc, 4),
                     "targets": targets, "tols": tol_rows})
        print(f"{name} ell={ell}: k_cong={kappa_cong:.2f} gap1e-2={targets['gap_1e-2']['total_matvecs'] if targets['gap_1e-2'] else None} exc1e-6={targets['exc_1e-6']['total_matvecs'] if targets['exc_1e-6'] else None}", flush=True)
    return {"n": n, "m": m, "k": k, "sigma": sigma, "nnz_w": int((w > 0).sum()), "exact_gap": exact_gap,
            "d_eff_1": d_eff_1, "kappa_B": kappa_B, "rows": rows, "o1_fail": o1_fail, "o3a": o3a_rows, "o3b": o3b_rows}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    apply_b, bounds_from_x, tols = load_adaptive_gap()
    U2 = torch.randn(12, 8, generator=torch.Generator().manual_seed(4041), dtype=torch.float64).T
    G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)
    U3 = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T
    s2 = eval_case("S2", U2, sensor_placement(U2.T @ U2, 3, sigma=0.5 ** 0.5, tol=1e-3)["weights"], 3, 0.5 ** 0.5, (0, 2, 4), apply_b, bounds_from_x, tols)
    s3 = eval_case("S3", U3, sensor_placement(U3.T @ U3, 10, sigma=1e-2, tol=1e-3)["weights"], 10, 1e-2, (0, 10, 20, 40, 80), apply_b, bounds_from_x, tols)

    o1_ok = s2["o1_fail"] is None and s3["o1_fail"] is None
    b0 = next((r for r in s3["rows"] if r["ell"] == 0), None)
    o2_cg_1e2 = b0["targets"]["gap_1e-2"]["cg_matvecs"] if b0 and b0["targets"]["gap_1e-2"] else None
    o2_cg_1e6 = b0["targets"]["exc_1e-6"]["cg_matvecs"] if b0 and b0["targets"]["exc_1e-6"] else None
    o2_ok = o2_cg_1e2 is not None and o2_cg_1e6 is not None
    o3a_ok = len(s3["o3a"]) == 2 and all(v["pass"] for v in s3["o3a"].values())
    o3b_ok = len(s3["o3b"]) == 2 and all(v["pass"] for v in s3["o3b"].values())

    go_ells = []
    if o1_ok and o2_ok and o3a_ok and o3b_ok:
        base_1e2 = b0["targets"]["gap_1e-2"]["total_matvecs"]
        base_1e6 = b0["targets"]["exc_1e-6"]["total_matvecs"]
        for r in s3["rows"]:
            if r["ell"] in (10, 20, 40, 80) and r["targets"]["gap_1e-2"] and r["targets"]["exc_1e-6"]:
                if r["targets"]["gap_1e-2"]["total_matvecs"] <= 0.5 * base_1e2 and r["targets"]["exc_1e-6"]["total_matvecs"] <= 0.5 * base_1e6:
                    go_ells.append(r["ell"])
    decision = "FAIL" if not (o1_ok and o2_ok and o3a_ok) else ("NYSTROM-GO" if go_ells else "NO-GO")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"S2": 4041, "S3": 4042, "nystrom": "7000 + ell"},
        "oracles": {
            "O1": o1_ok, "O2": o2_ok, "O2_s3_ell0_cg_gap1e2": o2_cg_1e2, "O2_s3_ell0_cg_exc1e6": o2_cg_1e6,
            "O2_predecessor_ref": {"gap_1e-2_cg": O2_REF_GAP1E2, "exc_1e-6_cg": O2_REF_EXC1E6},
            "O3a_spd": o3a_ok, "O3a_rows": s3["o3a"], "O3b_screen": o3b_ok, "O3b_rows": s3["o3b"],
        },
        "decision": decision, "smallest_go_ell": min(go_ells) if go_ells else None,
        "smallest_go_ell_over_deff": round(min(go_ells) / s3["d_eff_1"], 4) if go_ells else None,
        "cases": {"S2": s2, "S3": s3},
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} go_ells={go_ells} d_eff={s3['d_eff_1']:.2f} O1={o1_ok} O2={o2_ok} O3a={o3a_ok} O3b={o3b_ok} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
