"""End-to-end 3-stage causal effect intervention selection with calibrated posterior (P16 exit, #1937)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.p16.cases import cases as p16_cases
from torchoed.causal import effect_posterior, scm_parent_covariances, total_effect_gradient
from torchoed.causal_budget import budgeted_allocation, effect_objective

_spec = importlib.util.spec_from_file_location("p16_w95_run", REPO / "reports" / "p16-w95" / "run.py")
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
sample_scm = _mod.sample_scm

DT = torch.float64
BUDGETS = {"P16-C1": 30, "P16-C2": 30, "P16-C3": 48}
POLICIES = ("uniform", "observational", "adaptive", "oracle")


def _true_effect(B: torch.Tensor, src: int, dst: int) -> float:
    return float(torch.linalg.solve(torch.eye(B.shape[0], dtype=DT) - B, torch.eye(B.shape[0], dtype=DT))[dst, src].item())


def _fit_nodes(xtx: list[torch.Tensor], xty: list[torch.Tensor], sigma: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    means, covs = [], []
    for j, (G, rhs) in enumerate(zip(xtx, xty)):
        p = int(G.shape[0])
        if p == 0:
            means.append(torch.empty(0, dtype=DT))
            covs.append(torch.empty((0, 0), dtype=DT))
            continue
        inv_s2 = 1.0 / float(sigma[j].item()) ** 2
        eye = torch.eye(p, dtype=DT)
        L = torch.linalg.cholesky(eye + inv_s2 * G)
        covs.append(torch.cholesky_solve(eye, L))
        means.append(torch.cholesky_solve((inv_s2 * rhs).unsqueeze(-1), L).squeeze(-1))
    return means, covs


def _stage_counts(policy: str, stage: int, stage_n: int, targets: list[tuple[int, ...]], n_past: torch.Tensor,
                  B_lin: torch.Tensor, parents: torch.Tensor, sigma: torch.Tensor, src: int, dst: int) -> list[int]:
    K = len(targets)
    if policy == "observational":
        return [stage_n] + [0] * (K - 1)
    if policy == "uniform" or stage == 0:
        base, rem = divmod(stage_n, K)
        return [base + (1 if i < rem else 0) for i in range(K)]
    _, c_list = total_effect_gradient(B_lin, parents, src, dst)
    if all(c.numel() == 0 or float(c.abs().max().item()) == 0.0 for c in c_list):
        base, rem = divmod(stage_n, K)
        return [base + (1 if i < rem else 0) for i in range(K)]
    moments = scm_parent_covariances(B_lin, parents, targets, sigma, s=1.0)
    Q = [torch.outer(c, c) for c in c_list]
    F = effect_objective(moments, targets, sigma, Q, tau=1.0)
    res = budgeted_allocation(lambda n_add: F(n_add + n_past), torch.ones(K, dtype=DT), float(stage_n), tol=1e-7)
    return [int(x) for x in res["counts"].tolist()]


def _mean_se(vals: list[float]) -> tuple[float, float]:
    t = torch.tensor(vals, dtype=DT)
    return float(t.mean().item()), float((t.std(unbiased=True) / math.sqrt(len(vals))).item())


def run_case(case: dict, n_reps: int) -> dict:
    q, sigma, parents = case["q"], case["sigma"], case["adj"].bool()
    order, src, dst = case["topological_order"], case["effect_pair"]["source"], case["effect_pair"]["target"]
    n_total = BUDGETS[case["id"]]
    stage_n = n_total // 3
    targets = [()] + [(j,) for j in range(q)]
    pa_idx = [torch.nonzero(parents[j], as_tuple=False).flatten() for j in range(q)]
    n_edges = int(parents.sum().item())

    raw: dict[str, dict[str, list[float]]] = {p: {"se": [], "var": [], "cov": []} for p in POLICIES}
    for pol in POLICIES:
        for r in range(n_reps):
            g = torch.Generator().manual_seed(r)
            B_true = torch.zeros((q, q), dtype=DT)
            B_true[parents] = torch.randn(n_edges, generator=g, dtype=DT)
            theta_true = _true_effect(B_true, src, dst)
            xtx = [torch.zeros((len(pa), len(pa)), dtype=DT) for pa in pa_idx]
            xty = [torch.zeros(len(pa), dtype=DT) for pa in pa_idx]
            n_past = torch.zeros(len(targets), dtype=DT)
            for stage in range(3):
                if pol == "adaptive" and stage > 0:
                    means_cur, _ = _fit_nodes(xtx, xty, sigma)
                    B_lin = torch.zeros((q, q), dtype=DT)
                    for j, pa in enumerate(pa_idx):
                        if len(pa) > 0:
                            B_lin[j, pa] = means_cur[j]
                else:
                    B_lin = B_true
                cnts = _stage_counts(pol, stage, stage_n, targets, n_past, B_lin, parents, sigma, src, dst)
                for t_idx, m in enumerate(cnts):
                    if m <= 0:
                        continue
                    X = sample_scm(B_true, sigma, order, targets[t_idx], m, g)
                    for j, pa in enumerate(pa_idx):
                        if len(pa) > 0 and j not in targets[t_idx]:
                            Phi = X[:, pa]
                            xtx[j] += Phi.T @ Phi
                            xty[j] += Phi.T @ X[:, j]
                n_past += torch.tensor(cnts, dtype=DT)
            means, covs = _fit_nodes(xtx, xty, sigma)
            post = effect_posterior(means, covs, parents, src, dst)
            err = post["mean"] - theta_true
            raw[pol]["se"].append(err * err)
            raw[pol]["var"].append(post["variance"])
            raw[pol]["cov"].append(1.0 if abs(err) <= 1.96 * math.sqrt(max(0.0, post["variance"])) else 0.0)

    out_pol = {}
    for pol in POLICIES:
        mse, _ = _mean_se(raw[pol]["se"])
        mvar, _ = _mean_se(raw[pol]["var"])
        cov, _ = _mean_se(raw[pol]["cov"])
        d_var, d_se = _mean_se([a - b for a, b in zip(raw[pol]["var"], raw["uniform"]["var"])])
        cal_m, cal_se = _mean_se([s - v for s, v in zip(raw[pol]["se"], raw[pol]["var"])])
        z = cal_m / cal_se if cal_se > 0.0 else 0.0
        if abs(z) > 4.0:
            raise RuntimeError(f"Calibration failure on {case['id']} {pol}: |z|={abs(z):.2f} > 4")
        out_pol[pol] = {
            "mse": mse, "mean_variance": mvar, "coverage_95_normal": cov,
            "var_diff_vs_uniform": d_var, "var_diff_se": d_se, "calibration_z": z,
        }
    return {"case": case["id"], "q": q, "n": n_total, "stages": 3, "replicates": n_reps,
            "effect_pair": [src, dst], "policies": out_pol}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="Run P16-C1..C3 with 1000 replicates and write results.json")
    ap.add_argument("--replicates", type=int, default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    n_reps = args.replicates if args.replicates is not None else (1000 if args.full else 50)
    want = ("P16-C1", "P16-C2", "P16-C3") if args.full else ("P16-C1",)
    all_cases = {c["id"]: c for c in p16_cases()}
    t0 = time.perf_counter()
    rows = [run_case(all_cases[cid], n_reps) for cid in want]
    wall = time.perf_counter() - t0
    for row in rows:
        print(f"\n### {row['case']} (q={row['q']}, n={row['n']}, R={row['replicates']})")
        print("| Policy | MSE | Mean Var | Cov (1.96sd) | Var - Uniform | z |")
        print("|---|---:|---:|---:|---:|---:|")
        for pol in POLICIES:
            m = row["policies"][pol]
            print(f"| {pol} | {m['mse']:.6f} | {m['mean_variance']:.6f} | {m['coverage_95_normal']:.3f} | "
                  f"{m['var_diff_vs_uniform']:+.6f} +- {m['var_diff_se']:.6f} | {m['calibration_z']:+.2f} |")
    if args.full:
        out_dir = REPO / "reports" / "p16-effect-workflow"
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {"replicates": n_reps, "wall_seconds": round(wall, 2), "torch_version": torch.__version__,
                   "python_version": platform.python_version(), "cpu": platform.processor(), "cases": rows}
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {out_dir / 'results.json'} in {wall:.2f} s")


if __name__ == "__main__":
    main()
