"""P16 W95 certified integer allocations under intervention costs vs random, 200 seeds (#1917)."""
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
from torchoed.causal import scm_covariances, scm_parent_covariances, total_effect_gradient
from torchoed.causal_budget import budgeted_allocation, effect_objective, graph_objective, parameter_objective

_spec = importlib.util.spec_from_file_location("_p16_w95_run", REPO / "reports" / "p16-w95" / "run.py")
assert _spec is not None and _spec.loader is not None
_p16_w95 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p16_w95)
sample_scm = _p16_w95.sample_scm

ROOT, DT = Path(__file__).resolve().parent, torch.float64
METRICS = ("identical_mass", "log_mass", "shd", "effect_se")
POLICIES = ("observational", "random", "parameter", "graph", "effect")


def _mean_se(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mu = sum(vals) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))
    return {"mean": mu, "se": sd / math.sqrt(n)}


def eval_case(case: dict) -> dict:
    q, budget, adj, B, sigma = case["q"], case["budget_n"], case["adj"], case["B"], case["sigma"]
    order, parents = case["topological_order"], adj.bool()
    src, dst = case["effect_pair"]["source"], case["effect_pair"]["target"]
    true_eff = float(case["effect_pair"]["true_total_effect"])
    targets = [()] + [(j,) for j in range(q)]
    costs = torch.tensor([1.0] + [3.0] * q, dtype=DT)
    cands = case["candidates"]
    prior = torch.full((len(cands),), 1.0 / len(cands), dtype=DT)
    covs = [scm_covariances(c["B"], targets, c["sigma"], s=1.0) for c in cands]

    classes: list[list[int]] = []
    for k in range(len(cands)):
        for cls in classes:
            if all(float((covs[k][t] - covs[cls[0]][t]).abs().max().item()) <= 1e-10 for t in range(len(targets))):
                cls.append(k)
                break
        else:
            classes.append([k])
    id_class = next(cls for cls in classes if 0 in cls)
    shds = [int((c["adj"] != adj).sum().item()) for c in cands]

    g_prior, n_edges = torch.Generator().manual_seed(95), int(parents.sum().item())
    pa_idx = [torch.nonzero(parents[j], as_tuple=False).flatten() for j in range(q)]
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

    objs = {
        "parameter": parameter_objective(moments, targets, sigma, tau=1.0),
        "graph": graph_objective(covs, prior),
        "effect": effect_objective(moments, targets, sigma, Q, tau=1.0),
    }
    certified, allocs = {}, {"observational": [budget] + [0] * q}
    for name, obj in objs.items():
        res = budgeted_allocation(obj, costs, float(budget))
        cnts = [int(x) for x in res["counts"].tolist()]
        val, loss = float(res["value"]), float(res["loss"])
        allocs[name] = cnts
        certified[name] = {
            "counts": cnts, "cost": float(res["cost"]), "value": val,
            "loss": loss, "relative_loss": loss / abs(val) if val != 0.0 else 0.0,
        }

    chol = [[torch.linalg.cholesky(S) for S in row] for row in covs]
    logdet = [[float(2.0 * L.diagonal().log().sum().item()) for L in row] for row in chol]
    eye_q = torch.eye(q, dtype=DT)
    per_policy: dict[str, dict[str, list[float]]] = {p: {m: [] for m in METRICS} for p in POLICIES}
    for pname in POLICIES:
        for seed in range(200):
            g = torch.Generator().manual_seed(seed)
            if pname == "random":
                n_int = budget // 3
                cnts = [budget - 3 * n_int] + [0] * q
                for p in torch.randint(1, q + 1, (n_int,), generator=g).tolist():
                    cnts[p] += 1
            else:
                cnts = allocs[pname]
            xs = [sample_scm(B, sigma, order, targets[t], cnts[t], g) if cnts[t] > 0 else None for t in range(q + 1)]
            ll = torch.zeros(len(cands), dtype=DT)
            for k in range(len(cands)):
                ll[k] = sum(
                    -0.5 * (X.shape[0] * logdet[k][t] + float(torch.linalg.solve_triangular(chol[k][t], X.T, upper=False).square().sum().item()))
                    for t, X in enumerate(xs) if X is not None
                )
            log_post = ll + prior.log()
            log_post = log_post - torch.logsumexp(log_post, dim=0)
            post = log_post.exp()
            best_cls = max(classes, key=lambda cls: float(post[cls].sum().item()))
            B_hat = torch.zeros((q, q), dtype=DT)
            for j in range(q):
                pa = pa_idx[j]
                parts = [X for t, X in enumerate(xs) if X is not None and j not in targets[t]] if len(pa) else []
                if parts:
                    D_j = torch.cat(parts, dim=0)
                    Xp, yj, inv_s2 = D_j[:, pa], D_j[:, j], 1.0 / float(sigma[j].item() ** 2)
                    B_hat[j, pa] = torch.linalg.solve(torch.eye(len(pa), dtype=DT) + inv_s2 * (Xp.T @ Xp), inv_s2 * (Xp.T @ yj))
            eff_hat = float(torch.linalg.solve(eye_q - B_hat, eye_q)[dst, src].item())
            per_policy[pname]["identical_mass"].append(float(post[id_class].sum().item()))
            per_policy[pname]["log_mass"].append(float(torch.logsumexp(log_post[id_class], dim=0).item()))
            per_policy[pname]["shd"].append(float(min(shds[k] for k in best_cls)))
            per_policy[pname]["effect_se"].append((eff_hat - true_eff) ** 2)

    policies_out = {}
    for pname in POLICIES:
        entry: dict = {"summary": {m: _mean_se(per_policy[pname][m]) for m in METRICS}}
        if pname in certified:
            entry["allocation"] = certified[pname]
            entry["paired_vs_random"] = {
                m: _mean_se([a - b for a, b in zip(per_policy[pname][m], per_policy["random"][m])]) for m in METRICS
            }
        elif pname == "observational":
            entry["allocation"] = {"counts": allocs[pname], "cost": float(budget)}
        policies_out[pname] = entry
    return {"id": case["id"], "q": q, "budget": budget, "costs": [1, 3],
            "identical_candidates": id_class, "equivalence_classes": classes, "policies": policies_out}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    results = [eval_case(c) for c in p16_cases() if c["id"] in {"P16-C1", "P16-C2", "P16-C3"}]
    out = {
        "environment": {
            "cpu": platform.processor(), "python": platform.python_version(), "torch": torch.__version__,
            "threads": 1, "seeds": [0, 199], "wall_seconds": time.perf_counter() - t0,
        },
        "cases": results,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
