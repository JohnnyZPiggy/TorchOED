"""P8 / L04 probe: §355 KKT-margin prediction vs actual §346(A) zero-fixes on S4 (#2614)."""
from __future__ import annotations

import importlib.util, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement

ROOT = Path(__file__).resolve().parents[2]


def load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def h_thresh(r: float) -> float:
    return float("inf") if math.isinf(r) else (0.0 if r <= 1.0 else math.log(((r + 1.0) ** 2) / (4.0 * r)))


def pair_r(p: float, q: float, h2: float) -> float:
    delta = q - p
    if delta <= 0.0:
        return 1.0
    det = max(0.0, p * q - h2)
    return float("inf") if det <= 0.0 else ((math.sqrt(delta * delta + 4.0 * det) + delta) ** 2) / (4.0 * det)


def min_r_box(p_s: float, q_s: float, h_s: float, d: float) -> float:
    h_rad = d * math.sqrt(p_s * q_s) / (1.0 - d)
    p = torch.linspace(p_s / (1.0 + d), p_s / (1.0 - d), 21, dtype=torch.float64)[:, None, None]
    q = torch.linspace(q_s / (1.0 + d), q_s / (1.0 - d), 201, dtype=torch.float64)[None, :, None]
    h = torch.linspace(max(0.0, abs(h_s) - h_rad), abs(h_s) + h_rad, 21, dtype=torch.float64)[None, None, :]
    det = p * q - h * h
    delta = (q - p).expand_as(det)
    if bool(((det > 0.0) & (delta <= 0.0)).any()):
        return 1.0
    valid = (det > 0.0) & (delta > 0.0)
    if not bool(valid.any()):
        return 1.0
    dv, ev = delta[valid], det[valid]
    return float((((torch.sqrt(dv * dv + 4.0 * ev) + dv) ** 2) / (4.0 * ev)).min().item())


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2553 = load_mod("p2553_probe", "reports/p8-l04-gap-safe-screening/probe.py")
    p2569 = load_mod("p2569_probe", "reports/p8-l04-pairwise-screening/probe.py")
    ref2587 = json.loads((ROOT / "reports/p8-l04-sparse-relaxed-screening/results.json").read_text(encoding="utf-8"))
    ref_za = {r["tol"]: r["nZ_A"] for r in ref2587["rows"] if r["cg_tol"] == 1e-6}

    g = torch.Generator().manual_seed(4043)
    G_mat = torch.randn(50, 300, generator=g, dtype=torch.float64)
    sc = torch.logspace(0, -1, 300, dtype=torch.float64)[torch.randperm(300, generator=g)]
    U, k, sigma, cg_tol = G_mat * sc, 10, 1.0, 1e-6
    K = U.T @ U

    w_star = sensor_placement(K, k, sigma=sigma, tol=1e-10)["weights"]
    A_star, psi_star, g_star, gap_star = p2553.dense_eval(U, w_star, k, sigma)
    Gamma_star = U.T @ torch.linalg.solve(A_star, U)
    top_vals, top_idx = torch.topk(g_star, k)
    tau_star, g_max = float(top_vals[-1]), float(g_star.max())

    zeros_all = w_star <= 1e-9
    mu = tau_star - g_star
    counted = zeros_all & (mu > 1e-6)
    excluded = zeros_all & ~counted
    counted_idx = torch.where(counted)[0].tolist()
    mu_counted, mu_ratio = mu[counted], mu[counted] / g_max

    psi = torch.full((300,), -1.0, dtype=torch.float64)
    psi_angle = torch.full((300,), -1.0, dtype=torch.float64)
    G_opt = {}
    for i in counted_idx:
        mui = float(mu[i])
        di, ri = mui / (4.0 * g_max), 1.0 + 3.0 * mui / (8.0 * g_max)
        cap_d = (di * di) / (2.0 * (1.0 + di))
        psi[i] = min(cap_d, 0.5 * h_thresh(ri))
        p_s = float(Gamma_star[i, i])
        min_h_box, min_h_opt = float("inf"), float("inf")
        for j in top_idx.tolist():
            q_s, h_s = float(Gamma_star[j, j]), float(Gamma_star[i, j])
            min_h_opt = min(min_h_opt, h_thresh(pair_r(p_s, q_s, h_s * h_s)))
            min_h_box = min(min_h_box, h_thresh(min_r_box(p_s, q_s, h_s, di)))
        psi_angle[i] = min(cap_d, 0.5 * min_h_box)
        G_opt[i] = min_h_opt

    o2_fails = []
    for i in counted_idx:
        g_half = 1e6 if math.isinf(G_opt[i]) else 0.5 * G_opt[i]
        z_opt, _ = p2569.pairwise_from_box(g_star, g_star, Gamma_star, Gamma_star, g_half, k)
        if not bool(z_opt[i]):
            o2_fails.append({"idx": i, "mu": float(mu[i]), "G_i": G_opt[i]})

    rows, o1_fails, o1_angle_fails, o3_diffs = [], [], [], []
    for tol in p2553.ITER_TOLS:
        w_t = sensor_placement(K, k, sigma=sigma, tol=tol)["weights"]
        A_t, psi_t, _, g_fw_exact = p2553.dense_eval(U, w_t, k, sigma)
        exact_gap = max(0.0, psi_star - psi_t)
        Gamma_t = U.T @ torch.linalg.solve(A_t, U)
        g_diag = Gamma_t.diag()
        G_bar = float(sensor_gap_bound(U, w_t, k, sigma=sigma, cg_tol=cg_tol)["gap"])

        ZA_bar, _ = p2569.pairwise_from_box(g_diag, g_diag, Gamma_t, Gamma_t, G_bar, k)
        ZA_ex, _ = p2569.pairwise_from_box(g_diag, g_diag, Gamma_t, Gamma_t, exact_gap, k)
        p_bar, p_ex = counted & (G_bar <= psi), counted & (exact_gap <= psi)
        pa_bar, pa_ex = counted & (G_bar <= psi_angle), counted & (exact_gap <= psi_angle)

        for gap_name, G_val, pmask, amask, dst in (
            ("G_bar", G_bar, p_bar, ZA_bar, o1_fails),
            ("exact_gap", exact_gap, p_ex, ZA_ex, o1_fails),
            ("G_bar_angle", G_bar, pa_bar, ZA_bar, o1_angle_fails),
            ("exact_gap_angle", exact_gap, pa_ex, ZA_ex, o1_angle_fails),
        ):
            for idx in torch.where(pmask & ~amask)[0].tolist():
                dst.append({"tol": tol, "gap_type": gap_name, "idx": idx, "mu": float(mu[idx]), "G": G_val})

        n_a_bar, n_a_ex = int(ZA_bar.sum()), int(ZA_ex.sum())
        n_p_bar, n_p_ex = int(p_bar.sum()), int(p_ex.sum())
        n_pa_bar, n_pa_ex = int(pa_bar.sum()), int(pa_ex.sum())
        if tol in ref_za and n_a_bar != ref_za[tol]:
            o3_diffs.append({"tol": tol, "got": n_a_bar, "ref_2587": ref_za[tol]})

        rows.append({
            "tol": tol, "G_bar": G_bar, "exact_gap": exact_gap, "G_fw_exact": g_fw_exact,
            "N_pred_G_bar": n_p_bar, "N_pred_angle_G_bar": n_pa_bar, "actual_A_G_bar": n_a_bar,
            "ratio_pred_G_bar": n_p_bar / n_a_bar if n_a_bar else None,
            "ratio_angle_G_bar": n_pa_bar / n_a_bar if n_a_bar else None,
            "N_pred_exact": n_p_ex, "N_pred_angle_exact": n_pa_ex, "actual_A_exact": n_a_ex,
            "ratio_pred_exact": n_p_ex / n_a_ex if n_a_ex else None,
            "ratio_angle_exact": n_pa_ex / n_a_ex if n_a_ex else None,
        })

    o1_ok, o2_ok, o3_ok = not o1_fails, not o2_fails, not o3_diffs
    elig = [r for r in rows if r["actual_A_G_bar"] >= 20]
    if not (o1_ok and o2_ok and o3_ok):
        decision = "FAIL"
    elif elig and all(r["N_pred_G_bar"] >= 0.5 * r["actual_A_G_bar"] for r in elig):
        decision = "PREDICTIVE"
    elif elig and all(r["N_pred_angle_G_bar"] >= 0.5 * r["actual_A_G_bar"] for r in elig):
        decision = "ANGLE-NEEDED"
    else:
        decision = "LOOSE"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = {
        "git_sha": sha,
        "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__},
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4), "seed": 4043,
        "instance": {
            "name": "S4", "n": 50, "m": 300, "k": k, "sigma": sigma, "cg_tol": cg_tol,
            "psi_star": psi_star, "gap_star": gap_star, "tau_star": tau_star, "g_max": g_max,
            "n_zeros_le_1e9": int(zeros_all.sum()), "n_counted": len(counted_idx), "n_excluded": int(excluded.sum()),
        },
        "mu_distribution": {
            "min": float(mu_counted.min()), "median": float(mu_counted.median()), "max": float(mu_counted.max()),
            "frac_ratio_lt_1e2": float((mu_ratio < 1e-2).float().mean()),
            "min_ratio": float(mu_ratio.min()), "median_ratio": float(mu_ratio.median()),
        },
        "oracles": {
            "O1": o1_ok, "O1_fails": o1_fails, "O1_angle": not o1_angle_fails, "O1_angle_fails": o1_angle_fails,
            "O2": o2_ok, "O2_fails": o2_fails, "O3": o3_ok, "O3_diffs": o3_diffs,
        },
        "decision": decision, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_ok} O1_ang={not o1_angle_fails} O2={o2_ok} O3={o3_ok} counted={len(counted_idx)} excl={int(excluded.sum())} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
