"""P8 / L04 measurement: library sensor_gap_bound with §198(d) quadratic interval vs base."""
from __future__ import annotations
import json, os, platform, subprocess, sys, tempfile, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement

BASE_REF = "b90d21e6"
TAUS, TOLS = (1e-2, 1e-4, 1e-6), tuple(10.0 ** (-p) for p in range(1, 11))


def build_cases():
    U2 = torch.randn(12, 8, generator=torch.Generator().manual_seed(4041), dtype=torch.float64).T
    G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)
    U3 = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T
    return {
        "S2": (U2, sensor_placement(U2.T @ U2, 3, sigma=0.5 ** 0.5, tol=1e-3)["weights"], 3, 0.5 ** 0.5),
        "S3": (U3, sensor_placement(U3.T @ U3, 10, sigma=1e-2, tol=1e-3)["weights"], 10, 1e-2),
    }


def exact_fw_small(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float) -> float:
    K, inv_s2, s = U.T @ U, 1.0 / (sigma * sigma), w.clamp_min(0.0).sqrt()
    Lc = torch.linalg.cholesky(torch.eye(U.shape[1], dtype=torch.float64) + inv_s2 * (s.unsqueeze(1) * K * s.unsqueeze(0)))
    Z = torch.linalg.solve_triangular(Lc, s.unsqueeze(1) * K, upper=False)
    g = inv_s2 * (torch.diagonal(K) - inv_s2 * Z.square().sum(dim=0))
    return float(g.topk(k).values.sum() - (w * g).sum())


def exact_fw_big(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float) -> tuple[float, torch.Tensor]:
    inv_s2 = 1.0 / (sigma * sigma)
    B = torch.eye(U.shape[0], dtype=torch.float64) + inv_s2 * (U @ (w.unsqueeze(1) * U.T))
    g = inv_s2 * (U * torch.linalg.solve(B, U)).sum(dim=0)
    return float(g.topk(k).values.sum() - (w * g).sum()), g


def count_matvecs(U: torch.Tensor, w: torch.Tensor, sigma: float, cg_tol: float, cg_max_iter: int = 1000) -> int:
    inv_s2, w_col, u2 = 1.0 / (sigma * sigma), w.unsqueeze(1), U.square().sum(dim=0)
    X, R, P, rr = torch.zeros_like(U), U.clone(), U.clone(), u2.clone()
    tol_vec, col_iters = cg_tol * u2.sqrt(), torch.zeros(U.shape[1], dtype=torch.int64)
    active = rr.sqrt() > tol_vec
    for _ in range(cg_max_iter):
        if not bool(active.any()):
            break
        col_iters += active.to(torch.int64)
        AP = P + inv_s2 * (U @ (w_col * (U.T @ P)))
        pAp = (P * AP).sum(dim=0)
        alpha = torch.where(active & (pAp > 0.0), rr / pAp.clamp_min(1e-300), 0.0)
        X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
        rr_new = R.square().sum(dim=0)
        beta = torch.where(active & (rr > 0.0), rr_new / rr.clamp_min(1e-300), 0.0)
        rr, active = rr_new, rr_new.sqrt() > tol_vec
        P = torch.where(active.unsqueeze(0), R + P * beta.unsqueeze(0), 0.0)
    return int(col_iters.sum())


def run_base_eval(base_src: Path) -> dict:
    code = (
        "import json, torch; from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement\n"
        "TOLS = [10.0**(-p) for p in range(1, 11)]\n"
        "U2 = torch.randn(12, 8, generator=torch.Generator().manual_seed(4041), dtype=torch.float64).T\n"
        "G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)\n"
        "U3 = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T\n"
        "cases = {'S2': (U2, sensor_placement(U2.T@U2, 3, sigma=0.5**0.5, tol=1e-3)['weights'], 3, 0.5**0.5),\n"
        "         'S3': (U3, sensor_placement(U3.T@U3, 10, sigma=1e-2, tol=1e-3)['weights'], 10, 1e-2)}\n"
        "out = {c: [{'tol': t, 'gap': float(r['gap']), 'cg_iterations': int(r['cg_iterations'])} "
        "for t in TOLS for r in [sensor_gap_bound(U, w, k, sigma=s, cg_tol=t, cg_max_iter=1000)]] "
        "for c, (U, w, k, s) in cases.items()}\n"
        "print(json.dumps(out))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(base_src)}
    return json.loads(subprocess.check_output([sys.executable, "-c", code], env=env, text=True))


def first_hit(rows: list[dict], key: str, tau: float):
    for r in rows:
        if r[key] <= tau:
            return {"tol": r["tol"], "matvecs": r["matvecs"], "excess": r[key]}
    return None


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    base_sha = subprocess.check_output(["git", "rev-parse", BASE_REF], cwd=ROOT, text=True).strip()
    prev = json.loads((ROOT / "reports/p8-l04-adaptive-gap/results.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        wt = Path(td) / "base"
        subprocess.run(["git", "worktree", "add", "--detach", str(wt), base_sha], cwd=ROOT, check=True, capture_output=True)
        try:
            base_res = run_base_eval(wt / "src")
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT, check=True, capture_output=True)

    out_cases, o1_viols, o2_viols, o3_max_diff = {}, 0, 0, 0.0
    max_lo_err, max_hi_err = float("-inf"), float("-inf")
    for name, (U, w, k, sigma) in build_cases().items():
        gw_small = exact_fw_small(U, w, k, sigma)
        gw, g_big = exact_fw_big(U, w, k, sigma)
        prev_by_tol = {r["tol"]: r["gap_int"] for r in prev["cases"][name]["uniform"]}
        rows = []
        for idx, t in enumerate(TOLS):
            new_r = sensor_gap_bound(U, w, k, sigma=sigma, cg_tol=t, cg_max_iter=1000)
            old_r = base_res[name][idx]
            mv = count_matvecs(U, w, sigma, t, 1000)
            ng, og = float(new_r["gap"]), float(old_r["gap"])
            o1_viols += int(ng < gw - 1e-12)
            o2_viols += int(ng > og + 1e-12)
            max_lo_err = max(max_lo_err, float((new_r["grad_lower"] - g_big).max()))
            max_hi_err = max(max_hi_err, float((g_big - new_r["grad_upper"]).max()))
            diff_o3 = abs(ng - prev_by_tol[t])
            o3_max_diff = max(o3_max_diff, diff_o3)
            rows.append({
                "tol": t, "matvecs": mv, "cg_iterations_new": int(new_r["cg_iterations"]),
                "cg_iterations_old": int(old_r["cg_iterations"]),
                "old_gap": og, "new_gap": ng, "old_excess": og - gw, "new_excess": ng - gw,
                "o3_diff": diff_o3,
            })
        headline = {f"{tau:g}": {"old": first_hit(rows, "old_excess", tau), "new": first_hit(rows, "new_excess", tau)} for tau in TAUS}
        out_cases[name] = {
            "n": int(U.shape[0]), "m": int(U.shape[1]), "k": k, "sigma": sigma,
            "exact_gap": gw, "exact_gap_big": gw, "exact_gap_small": gw_small, "exact_gap_diff": gw_small - gw,
            "rows": rows, "headline": headline,
        }

    s3_rows = out_cases["S3"]["rows"]
    s3_new_le_1e2 = any(r["tol"] <= 1e-7 and r["new_excess"] <= 1e-2 for r in s3_rows)
    s3_old_le_1e2 = any(r["old_excess"] <= 1e-2 for r in s3_rows)
    grad_ok = max_lo_err <= 1e-12 and max_hi_err <= 1e-12
    improved = (o1_viols == 0 and o2_viols == 0 and grad_ok and s3_new_le_1e2 and not s3_old_le_1e2)
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "head_sha": head_sha, "base_sha": base_sha, "host": host,
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "oracles": {
            "o1_violations": o1_viols, "o2_violations": o2_viols, "o3_max_diff": o3_max_diff,
            "max_grad_lower_minus_g_big": max_lo_err, "max_g_big_minus_grad_upper": max_hi_err,
        },
        "decision": "MEASURED_IMPROVEMENT" if improved else "REJECTED",
        "cases": out_cases,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={out['decision']} o1={o1_viols} o2={o2_viols} o3={o3_max_diff:.3e} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
