"""P16 W95 Bayes-risk allocation (§280) vs effect, random, and observational, 200 seeds (#1962)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import platform
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.p16.cases import cases as p16_cases
from torchoed.causal import (
    bayes_risk_allocation,
    effect_allocation,
    effect_bayes_risk,
    effect_posterior,
    scm_parent_covariances,
    total_effect_gradient,
)

_spec = importlib.util.spec_from_file_location("_p16_w95_run", REPO / "reports" / "p16-w95" / "run.py")
assert _spec is not None and _spec.loader is not None
_p16_w95 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p16_w95)
largest_remainder, sample_scm = _p16_w95.largest_remainder, _p16_w95.sample_scm

ROOT, DT = Path(__file__).resolve().parent, torch.float64
POLICIES = ("bayes_risk", "effect", "random", "observational")


def _mean_se(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mu = sum(vals) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))
    return {"mean": mu, "se": sd / math.sqrt(n)}


def _paired_z(a: list[float], b: list[float]) -> dict[str, float]:
    s = _mean_se([x - y for x, y in zip(a, b)])
    s["z"] = s["mean"] / s["se"] if s["se"] > 0.0 else 0.0
    return s


def eval_case(case: dict) -> dict:
    q, n, parents, sigma = case["q"], case["budget_n"], case["adj"].bool(), case["sigma"]
    order = case["topological_order"]
    src, dst = case["effect_pair"]["source"], case["effect_pair"]["target"]
    targets = [()] + [(j,) for j in range(q)]
    pa_idx = [torch.nonzero(parents[j], as_tuple=False).flatten() for j in range(q)]
    n_edges, eye_q = int(parents.sum().item()), torch.eye(q, dtype=DT)

    # §268 effect allocation (exact setup from reports/p16-w95/run.py: 200 draws, seed 95, tau=1).
    g_prior = torch.Generator().manual_seed(95)
    moments = [[torch.zeros((len(pa), len(pa)), dtype=DT) for pa in pa_idx] for _ in targets]
    Q = [torch.zeros((len(pa), len(pa)), dtype=DT) for pa in pa_idx]
    for _ in range(200):
        Bd = torch.zeros((q, q), dtype=DT)
        Bd[parents] = torch.randn(n_edges, generator=g_prior, dtype=DT)
        m_d = scm_parent_covariances(Bd, parents, targets, sigma, s=1.0)
        for t in range(len(targets)):
            for j in range(q):
                moments[t][j] += m_d[t][j] / 200.0
        _, c_list = total_effect_gradient(Bd, parents, src, dst)
        for j in range(q):
            Q[j] += torch.outer(c_list[j], c_list[j]) / 200.0

    step = max(1, n // 10)
    br_res = bayes_risk_allocation(
        parents, sigma, tau=1.0, targets=targets, budget=n, source=src, target=dst,
        kappa=1.0, draws=2_000, step=step, seed=280,
    )
    allocs = {
        "bayes_risk": [int(c) for c in br_res["counts"].tolist()],
        "effect": largest_remainder(effect_allocation(moments, targets, n, sigma, Q, tau=1.0)["weights"], n),
        "random_balanced": largest_remainder(torch.tensor([0.0] + [1.0 / q] * q, dtype=DT), n),
        "observational": [n] + [0] * q,
    }

    risk_20k = {}
    for pname in POLICIES:
        cnts = allocs["random_balanced"] if pname == "random" else allocs[pname]
        risk_20k[pname] = effect_bayes_risk(
            parents, sigma, tau=1.0, targets=targets, counts=torch.tensor(cnts, dtype=torch.long),
            source=src, target=dst, kappa=1.0, draws=20_000,
            generator=torch.Generator().manual_seed(28000 + q),
        )

    se_by_p: dict[str, list[float]] = {p: [] for p in POLICIES}
    var_by_p: dict[str, list[float]] = {p: [] for p in POLICIES}
    for seed in range(200):
        g_w = torch.Generator().manual_seed(seed)
        B_true = torch.zeros((q, q), dtype=DT)
        B_true[parents] = torch.randn(n_edges, generator=g_w, dtype=DT)
        theta_true = float(torch.linalg.solve(eye_q - B_true, eye_q)[dst, src].item())
        for pname in POLICIES:
            g_d = torch.Generator().manual_seed(10_000 + seed)
            if pname == "random":
                g_rand = torch.Generator().manual_seed(20_000 + seed)
                cnts = [0] * (q + 1)
                for pick in torch.randint(1, q + 1, (n,), generator=g_rand).tolist():
                    cnts[pick] += 1
            else:
                cnts = allocs[pname]
            xs = [sample_scm(B_true, sigma, order, targets[t], cnts[t], g_d) if cnts[t] > 0 else None for t in range(q + 1)]
            means, covs = [], []
            for j in range(q):
                pa = pa_idx[j]
                if len(pa) == 0:
                    means.append(torch.zeros(0, dtype=DT))
                    covs.append(torch.zeros((0, 0), dtype=DT))
                    continue
                parts = [X for t, X in enumerate(xs) if X is not None and j not in targets[t]]
                if not parts:
                    means.append(torch.zeros(len(pa), dtype=DT))
                    covs.append(torch.eye(len(pa), dtype=DT))
                else:
                    D_j = torch.cat(parts, dim=0)
                    Xp, yj, inv_s2 = D_j[:, pa], D_j[:, j], 1.0 / float(sigma[j].item() ** 2)
                    Hj = torch.eye(len(pa), dtype=DT) + inv_s2 * (Xp.T @ Xp)
                    L = torch.linalg.cholesky(0.5 * (Hj + Hj.T))
                    covs.append(torch.cholesky_inverse(L))
                    means.append(torch.cholesky_solve(inv_s2 * (Xp.T @ yj.unsqueeze(-1)), L).squeeze(-1))
            post = effect_posterior(means, covs, parents, src, dst)
            se_by_p[pname].append((theta_true - post["mean"]) ** 2)
            var_by_p[pname].append(post["variance"])

    policies_out = {}
    for pname in POLICIES:
        policies_out[pname] = {
            "counts": allocs["random_balanced"] if pname == "random" else allocs[pname],
            "counts_note": "per-seed uniform single-node; counts shown is balanced reference for 20k Bayes risk" if pname == "random" else "fixed",
            "squared_error": _mean_se(se_by_p[pname]),
            "posterior_variance": _mean_se(var_by_p[pname]),
            "calibration_se_minus_var": _paired_z(se_by_p[pname], var_by_p[pname]),
            "paired_vs_random": _paired_z(se_by_p[pname], se_by_p["random"]),
            "paired_vs_effect": _paired_z(se_by_p[pname], se_by_p["effect"]),
            "bayes_risk_20k": risk_20k[pname],
        }
    return {
        "id": case["id"], "q": q, "budget_n": n, "step": step,
        "effect_pair": {"source": src, "target": dst},
        "bayes_risk_greedy": {"value_2k": float(br_res["value"]), "se_2k": float(br_res["se"])},
        "policies": policies_out,
    }


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    results = [eval_case(c) for c in p16_cases() if c["id"] in {"P16-C1", "P16-C2", "P16-C3"}]
    wall = time.perf_counter() - t0
    out = {
        "environment": {
            "cpu": platform.processor(), "python": platform.python_version(),
            "torch": torch.__version__, "threads": 1, "seeds": [0, 199],
            "tau": 1.0, "kappa": 1.0, "wall_seconds": wall,
            "command": ".venv\\Scripts\\python.exe reports/p16-bayes-risk/run.py",
        },
        "cases": results,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
