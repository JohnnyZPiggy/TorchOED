"""P8 / L04 probe: Nystrom preconditioner reuse along the Frank-Wolfe path on S3 (#2586)."""
from __future__ import annotations

import importlib.util, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement

ROOT = Path(__file__).resolve().parents[2]
ELL, CG_TOLS, MAX_ITER = 80, (1e-4, 1e-6, 1e-8), 1000


def load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def kappa_precond(A: torch.Tensor, precond) -> float:
    if precond is None:
        ev = torch.linalg.eigvalsh(0.5 * (A + A.T))
        return float(ev[-1] / ev[0])
    U_h, _, _, coeff_half = precond
    P_half = torch.eye(A.shape[0], dtype=torch.float64) + (U_h * coeff_half.squeeze(1).unsqueeze(0)) @ U_h.T
    S = P_half @ A @ P_half
    ev = torch.linalg.eigvalsh(0.5 * (S + S.T))
    return float(ev[-1] / ev[0])


def run_pcg_gap(U: torch.Tensor, w: torch.Tensor, k: int, inv_s2: float, cg_tol: float, precond, apply_pinv):
    w_col, u2 = w.unsqueeze(1), U.square().sum(dim=0)
    u_norm, cap = u2.sqrt(), inv_s2 * u2
    apply_a = lambda M: M + inv_s2 * (U @ (w_col * (U.T @ M)))
    X, R = torch.zeros_like(U), U.clone()
    Z = apply_pinv(R, precond)
    P, rz = Z.clone(), (R * Z).sum(dim=0)
    tol_vec, col_iters = cg_tol * u_norm, torch.zeros(U.shape[1], dtype=torch.int64)
    active = R.square().sum(dim=0).sqrt() > tol_vec
    for _ in range(MAX_ITER):
        if not bool(active.any()):
            break
        col_iters += active.to(torch.int64)
        AP = apply_a(P)
        pAp = (P * AP).sum(dim=0)
        alpha = torch.where(active & (pAp > 0.0), rz / pAp.clamp_min(1e-300), 0.0)
        X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
        active = R.square().sum(dim=0).sqrt() > tol_vec
        if not bool(active.any()):
            break
        Z = apply_pinv(R, precond)
        rz_new = (R * Z).sum(dim=0)
        beta = torch.where(active & (rz > 0.0), rz_new / rz.clamp_min(1e-300), 0.0)
        rz = rz_new
        P = torch.where(active.unsqueeze(0), Z + P * beta.unsqueeze(0), 0.0)

    AX = apply_a(X)
    E = U - AX
    r2, ux = E.square().sum(dim=0), (U * X).sum(dim=0)
    rn, q = r2.sqrt(), 2.0 * ux - (X * AX).sum(dim=0)
    gl = (inv_s2 * torch.maximum(ux - u_norm * rn, q)).clamp_min(0.0).minimum(cap)
    gu = (inv_s2 * torch.minimum(ux + u_norm * rn, q + r2)).clamp_min(0.0).minimum(cap)
    gap = float(gu.topk(k).values.sum() - (w * gl).sum())
    return int(col_iters.sum()), int(col_iters.max()), gap


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2553 = load_mod("p2553_probe", "reports/p8-l04-gap-safe-screening/probe.py")
    p2565 = load_mod("p2565_probe", "reports/p8-l04-nystrom-relaxed/probe.py")

    G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)
    U = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T
    n, m, k, sigma = 200, 300, 10, 1e-2
    inv_s2, K = 1.0 / (sigma * sigma), U.T @ U

    iter_tols = list(p2553.ITER_TOLS)
    rows, kappa_rows, o1_fail, o2_fail, o3_fail = [], [], None, None, None
    precond_w0, w0, w0_l1, kR0 = None, None, None, None
    g_bar_w0 = {}

    for idx, tol in enumerate(iter_tols):
        w_t = sensor_placement(K, k, sigma=sigma, tol=tol)["weights"]
        A, _, _, exact_gap = p2553.dense_eval(U, w_t, k, sigma)
        precond_f = p2565.build_nystrom(U, w_t.unsqueeze(1), inv_s2, ELL)
        if idx == 0:
            precond_w0, w0, w0_l1 = precond_f, w_t.clone(), float(w_t.abs().sum())
        rel_l1 = float((w_t - w0).abs().sum()) / w0_l1
        k0 = kappa_precond(A, None)
        kF = kappa_precond(A, precond_f)
        kR = kappa_precond(A, precond_w0)
        if idx == 0:
            kR0 = kR
        obs_drift = kR / kR0
        kappa_rows.append({"iter_idx": idx, "tol": tol, "exact_gap": exact_gap, "rel_l1_change": rel_l1, "kappa_0": k0, "kappa_F": kF, "kappa_R": kR, "obs_drift": obs_drift})

        for ctol in CG_TOLS:
            lib = sensor_gap_bound(U, w_t, k, sigma=sigma, cg_tol=ctol, precond_rank=0)
            lib_it = int(lib["cg_iterations"])
            res = {}
            for tag, pc, setup in (("0", None, 0), ("F", precond_f, ELL), ("R", precond_w0, ELL if idx == 0 else 0)):
                sum_it, max_it, g_bar = run_pcg_gap(U, w_t, k, inv_s2, ctol, pc, p2565.apply_pinv)
                tot_mv = sum_it + m + setup
                res[tag] = {"sum_col_iters": sum_it, "max_iter": max_it, "setup": setup, "total_matvecs": tot_mv, "G_bar": g_bar}
                if g_bar < exact_gap - 1e-10 * max(1.0, abs(exact_gap)) and o2_fail is None:
                    o2_fail = {"tol": tol, "cg_tol": ctol, "variant": tag, "G_bar": g_bar, "exact_gap": exact_gap}
            if res["0"]["max_iter"] != lib_it and o1_fail is None:
                o1_fail = {"tol": tol, "cg_tol": ctol, "probe_max_iter": res["0"]["max_iter"], "lib_cg_iterations": lib_it}

            if idx == 0:
                g_bar_w0[ctol] = res["R"]["G_bar"]
                drift_cert = None
            else:
                S_val = g_bar_w0[ctol] + res["R"]["G_bar"]
                S_nn = max(0.0, S_val)
                alpha = max(0.0, 1.0 - math.sqrt(2.0 * S_nn))
                beta = 1.0 + S_nn + math.sqrt(S_nn * S_nn + 2.0 * S_nn)
                ratio_ba = None if alpha == 0.0 else (beta / alpha)
                if ratio_ba is not None and obs_drift > ratio_ba * (1.0 + 1e-8) and o3_fail is None:
                    o3_fail = {"tol": tol, "cg_tol": ctol, "obs_drift": obs_drift, "beta_over_alpha": ratio_ba}
                drift_cert = {"S": S_val, "alpha": alpha, "beta": beta, "beta_over_alpha": ratio_ba, "vacuous": ratio_ba is None, "obs_drift": obs_drift}

            r_rf = res["R"]["total_matvecs"] / res["F"]["total_matvecs"]
            r_r0 = res["R"]["total_matvecs"] / res["0"]["total_matvecs"]
            ok_row = (r_rf <= 1.25) and (r_r0 <= 0.5)
            rows.append({
                "iter_idx": idx, "tol": tol, "cg_tol": ctol, "exact_gap": exact_gap, "lib_cg_iterations": lib_it,
                "v0": res["0"], "vF": res["F"], "vR": res["R"],
                "ratio_R_over_F": r_rf, "ratio_R_over_0": r_r0, "meets_reuse_bar": ok_row, "drift_cert": drift_cert,
            })
            print(f"tol={tol:.0e} ctol={ctol:.0e}: tot(0/F/R)={res['0']['total_matvecs']}/{res['F']['total_matvecs']}/{res['R']['total_matvecs']} R/F={r_rf:.3f} R/0={r_r0:.3f} kF={kF:.1f} kR={kR:.1f}", flush=True)

    later = [r for r in rows if r["iter_idx"] >= 1]
    first_later = [r for r in rows if r["iter_idx"] == 1]
    failed_later = [r for r in later if not r["meets_reuse_bar"]]
    o_ok = (o1_fail is None) and (o2_fail is None)
    if not o_ok:
        decision = "FAIL"
    elif all(r["meets_reuse_bar"] for r in later):
        decision = "REUSE-GO"
    elif all(r["meets_reuse_bar"] for r in first_later):
        decision = "REUSE-DECAYS"
    else:
        decision = "REUSE-NO-GO"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"S3": 4042, "nystrom": 7000 + ELL}, "ell": ELL,
        "max_rel_l1_change": max(kr["rel_l1_change"] for kr in kappa_rows),
        "oracles": {"O1": o1_fail is None, "O1_fail": o1_fail, "O2": o2_fail is None, "O2_fail": o2_fail, "O3": o3_fail is None, "O3_fail": o3_fail},
        "decision": decision, "first_failure": failed_later[0] if failed_later else None,
        "kappa_rows": kappa_rows, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_fail is None} O2={o2_fail is None} O3={o3_fail is None} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
