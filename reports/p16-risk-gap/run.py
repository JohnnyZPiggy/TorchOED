"""P16 W95 certified optimality gap of causal-effect allocations on P16-C1..C3 (§282, #1990)."""
from __future__ import annotations

import importlib.util, json, platform, subprocess, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.p16.cases import cases as p16_cases
from torchoed.causal import (
    bayes_risk_allocation, effect_allocation, effect_bayes_risk, effect_risk_lower_bound,
    risk_lower_bound_allocation, scm_parent_covariances, total_effect_gradient,
)

_spec = importlib.util.spec_from_file_location("_p16_w95_run", REPO / "reports" / "p16-w95" / "run.py")
assert _spec is not None and _spec.loader is not None
_p16_w95 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p16_w95)
largest_remainder = _p16_w95.largest_remainder
ROOT, DT = Path(__file__).resolve().parent, torch.float64


def eval_case(case: dict) -> dict:
    q, n, parents, sigma = case["q"], case["budget_n"], case["adj"].bool(), case["sigma"]
    src, dst = case["effect_pair"]["source"], case["effect_pair"]["target"]
    targets = [()] + [(j,) for j in range(q)]
    pa_idx = [torch.nonzero(parents[j], as_tuple=False).flatten() for j in range(q)]
    n_edges = int(parents.sum().item())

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

    br = bayes_risk_allocation(parents, sigma, 1.0, targets, n, src, dst, kappa=1.0, draws=2_000, step=max(1, n // 10), seed=280)
    allocs = {
        "bayes_risk": [int(c) for c in br["counts"].tolist()],
        "effect": largest_remainder(effect_allocation(moments, targets, n, sigma, Q, tau=1.0)["weights"], n),
        "observational": [n] + [0] * q,
        "random": largest_remainder(torch.tensor([0.0] + [1.0 / q] * q, dtype=DT), n),
    }
    lb_opt = risk_lower_bound_allocation(parents, sigma, 1.0, targets, n, src, dst, kappa=1.0)
    L_star = float(lb_opt["lower"])
    out_allocs = {}
    for name, cnts in allocs.items():
        ct = torch.tensor(cnts, dtype=torch.long)
        est = effect_bayes_risk(parents, sigma, 1.0, targets, ct, src, dst, kappa=1.0, draws=100_000,
                                generator=torch.Generator().manual_seed(282))
        bn = effect_risk_lower_bound(parents, sigma, 1.0, targets, ct, src, dst, kappa=1.0)
        r_hat, se = float(est["value"]), float(est["se"])
        gap = r_hat - L_star
        out_allocs[name] = {
            "counts": cnts, "R_hat": r_hat, "se": se, "B_n": float(bn["bound"]), "B_node": int(bn["node"]),
            "gap": gap, "rel_gap": gap / r_hat, "gap_upper_95": r_hat + 1.645 * se - L_star,
        }
    return {
        "id": case["id"], "q": q, "budget_n": n, "effect_pair": {"source": src, "target": dst},
        "lower_bound_opt": {
            "L_star": L_star, "value": float(lb_opt["value"]), "gap": float(lb_opt["gap"]),
            "iterations": int(lb_opt["iterations"]), "weights": [float(x) for x in lb_opt["weights"].tolist()],
        },
        "allocations": out_allocs,
    }


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    results = [eval_case(c) for c in p16_cases() if c["id"] in {"P16-C1", "P16-C2", "P16-C3"}]
    wall = time.perf_counter() - t0
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    out = {
        "environment": {
            "cpu": platform.processor(), "python": platform.python_version(), "torch": torch.__version__,
            "threads": 1, "library_sha": sha, "tau": 1.0, "kappa": 1.0, "draws_risk": 100_000, "seed_risk": 282,
            "wall_seconds": wall, "command": ".venv\\Scripts\\python.exe reports/p16-risk-gap/run.py",
        },
        "cases": results,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
