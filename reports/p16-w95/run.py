"""P16 W95 benchmark: observational vs random vs §265/§267/§268 allocations at matched budget (#1852)."""
from __future__ import annotations

import argparse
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
    _build_node_blocks,
    _eval_effect,
    effect_allocation,
    graph_allocation,
    graph_information_bounds,
    intervention_allocation,
    scm_covariances,
    scm_parent_covariances,
    total_effect_gradient,
)

ROOT = Path(__file__).resolve().parent
DT = torch.float64


def largest_remainder(weights: torch.Tensor, n: int) -> list[int]:
    scaled = [float(w) * n for w in weights.tolist()]
    floors = [int(math.floor(x)) for x in scaled]
    rem = n - sum(floors)
    order = sorted(range(len(scaled)), key=lambda i: (-(scaled[i] - floors[i]), i))
    for i in order[:rem]:
        floors[i] += 1
    return floors


def sample_scm(B: torch.Tensor, sigma: torch.Tensor, order: list[int], target: tuple[int, ...],
               m: int, g: torch.Generator) -> torch.Tensor:
    q = B.shape[0]
    X = torch.zeros((m, q), dtype=DT)
    for j in order:
        if j in target:
            X[:, j] = torch.randn(m, generator=g, dtype=DT)
        else:
            X[:, j] = X @ B[j] + sigma[j] * torch.randn(m, generator=g, dtype=DT)
    return X


def eval_case(case: dict) -> dict:
    q, n, adj, B, sigma = case["q"], case["budget_n"], case["adj"], case["B"], case["sigma"]
    order, parents = case["topological_order"], case["adj"].bool()
    src, dst = case["effect_pair"]["source"], case["effect_pair"]["target"]
    true_eff = float(case["effect_pair"]["true_total_effect"])
    targets = [()] + [(j,) for j in range(q)]
    cands = case["candidates"]
    prior = torch.full((len(cands),), 1.0 / len(cands), dtype=DT)
    covs = [scm_covariances(c["B"], targets, c["sigma"], s=1.0) for c in cands]

    # Equivalence classes under the full menu (1e-10 tolerance).
    classes: list[list[int]] = []
    for k in range(len(cands)):
        placed = False
        for cls in classes:
            if all(float((covs[k][t] - covs[cls[0]][t]).abs().max().item()) <= 1e-10 for t in range(len(targets))):
                cls.append(k)
                placed = True
                break
        if not placed:
            classes.append([k])
    id_class = next(cls for cls in classes if 0 in cls)
    shds = [int((c["adj"] != adj).sum().item()) for c in cands]

    # 200 prior draws (seed 95, tau=1) for §265 moments and §268 Q_j.
    g_prior = torch.Generator().manual_seed(95)
    n_edges = int(parents.sum().item())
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

    blocks, _ = _build_node_blocks(moments, targets, n, sigma)
    active_Q = [Q[j] for j in range(q) if len(pa_idx[j]) > 0]

    allocs = {
        "observational": [n] + [0] * q,
        "parameter": largest_remainder(intervention_allocation(moments, targets, n, sigma, tau=1.0)["weights"], n),
        "graph": largest_remainder(graph_allocation(covs, prior, n)["weights"], n),
        "effect": largest_remainder(effect_allocation(moments, targets, n, sigma, Q, tau=1.0)["weights"], n),
    }
    chol = [[torch.linalg.cholesky(S) for S in row] for row in covs]
    logdet = [[float(2.0 * L.diagonal().log().sum().item()) for L in row] for row in chol]
    eye_q = torch.eye(q, dtype=DT)

    policies = {}
    for pname in ("observational", "random", "parameter", "graph", "effect"):
        seed_rows, rand_counts = [], []
        for seed in range(5):
            g = torch.Generator().manual_seed(seed)
            if pname == "random":
                picks = torch.randint(1, q + 1, (n,), generator=g).tolist()
                cnts = [0] * (q + 1)
                for p in picks:
                    cnts[p] += 1
                rand_counts.append(cnts)
            else:
                cnts = allocs[pname]
            xs = [sample_scm(B, sigma, order, targets[t], cnts[t], g) if cnts[t] > 0 else None for t in range(q + 1)]
            # Graph posterior.
            ll = torch.zeros(len(cands), dtype=DT)
            for k in range(len(cands)):
                s_ll = 0.0
                for t, X in enumerate(xs):
                    if X is None:
                        continue
                    sol = torch.linalg.solve_triangular(chol[k][t], X.T, upper=False)
                    s_ll += -0.5 * (X.shape[0] * logdet[k][t] + float(sol.square().sum().item()))
                ll[k] = s_ll
            log_post = ll + prior.log()
            log_post = log_post - torch.logsumexp(log_post, dim=0)
            post = log_post.exp()
            log_mass = float(torch.logsumexp(log_post[id_class], dim=0).item())
            id_mass = float(post[id_class].sum().item())
            best_cls = max(classes, key=lambda cls: float(post[cls].sum().item()))
            shd = min(shds[k] for k in best_cls)
            # Effect posterior mean (§268 (d), tau=1, known DAG & sigma).
            B_hat = torch.zeros((q, q), dtype=DT)
            for j in range(q):
                pa = pa_idx[j]
                if len(pa) == 0:
                    continue
                parts = [X for t, X in enumerate(xs) if X is not None and j not in targets[t]]
                if not parts:
                    continue
                D_j = torch.cat(parts, dim=0)
                Xp, yj, inv_s2 = D_j[:, pa], D_j[:, j], 1.0 / float(sigma[j].item() ** 2)
                Hj = torch.eye(len(pa), dtype=DT) + inv_s2 * (Xp.T @ Xp)
                B_hat[j, pa] = torch.linalg.solve(Hj, inv_s2 * (Xp.T @ yj))
            eff_hat = float(torch.linalg.solve(eye_q - B_hat, eye_q)[dst, src].item())
            ct = torch.tensor(cnts, dtype=DT)
            gb = graph_information_bounds(covs, prior, ct)
            v_int = _eval_effect(ct / n, blocks, active_Q, 1.0)[0]
            seed_rows.append({
                "seed": seed, "counts": cnts, "identical_mass": id_mass, "shd": float(shd),
                "log_mass": log_mass, "effect_se": (eff_hat - true_eff) ** 2,
                "graph_L": float(gb["lower"].item()), "graph_U": float(gb["upper"].item()), "effect_v": float(v_int),
            })
        stats = {}
        for k in ("identical_mass", "shd", "log_mass", "effect_se", "graph_L", "graph_U", "effect_v"):
            vals = [r[k] for r in seed_rows]
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))
            stats[k] = {"mean": mu, "sd": sd}
        policies[pname] = {"counts": allocs[pname] if pname != "random" else rand_counts, "summary": stats, "seeds": seed_rows}
    return {
        "id": case["id"], "q": q, "budget_n": n, "effect_pair": case["effect_pair"],
        "identical_candidates": id_class, "equivalence_classes": classes, "policies": policies,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_ids", nargs="*", default=["P16-C1", "P16-C2", "P16-C3"])
    opts = parser.parse_args()
    wanted = {c if c.startswith("P16-") else f"P16-{c}" for c in opts.case_ids}
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    selected = [c for c in p16_cases() if c["id"] in wanted]
    results = [eval_case(c) for c in selected]
    wall = time.perf_counter() - t0
    env = {"cpu": platform.processor(), "python": platform.python_version(),
           "torch": torch.__version__, "threads": 1, "wall_seconds": wall}
    out = {"environment": env, "cases": results}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# P16 W95 Causal OED Benchmark (P16-C1..C3, #1852)", "",
        f"Environment: `{env['cpu']}`, Python `{env['python']}`, PyTorch `{env['torch']}`, 1 thread, float64.",
        f"Command: `.venv\\Scripts\\python.exe reports/p16-w95/run.py` (wall time `{wall:.2f} s`, seeds `0..4`).", "",
        "Note: `parameter` (§265) and `effect` (§268) know the true DAG and `sigma` (200 prior draws `w ~ N(0, 1)`, seed 95, `tau = 1`); `graph` (§267) uses the 8-candidate family with known candidate parameters.",
    ]
    for c in results:
        lines += ["", f"## {c['id']} (q={c['q']}, n={c['budget_n']}, pair={c['effect_pair']['source']}->{c['effect_pair']['target']})"]
        lines.append(f"Identifiability: candidates `{c['identical_candidates']}` induce identical interventional distributions across the entire menu (no design in the menu can separate them).")
        lines.append("Integer allocations `[empty, 0..q-1]`: " + "; ".join(
            f"`{p}`={c['policies'][p]['counts'] if p != 'random' else 'seed-dependent (uniform single-node)'}"
            for p in ("observational", "random", "parameter", "graph", "effect")
        ) + ".")
        lines += ["", "| Policy | Identical mass | SHD | Log mass | Effect SE | §267 [L, U] | §268 v |", "|---|---:|---:|---:|---:|---|---:|"]
        for p in ("observational", "random", "parameter", "graph", "effect"):
            s = c["policies"][p]["summary"]
            lines.append(
                f"| {p} | {s['identical_mass']['mean']:.4f} ± {s['identical_mass']['sd']:.4f} | "
                f"{s['shd']['mean']:.2f} ± {s['shd']['sd']:.2f} | "
                f"{s['log_mass']['mean']:.4f} ± {s['log_mass']['sd']:.4f} | "
                f"{s['effect_se']['mean']:.4f} ± {s['effect_se']['sd']:.4f} | "
                f"[{s['graph_L']['mean']:.3f}, {s['graph_U']['mean']:.3f}] | {s['effect_v']['mean']:.4f} |"
            )
    lines += [
        "", "## Summary",
        "1. With 5 seeds per case, no statistical significance claims are made.",
        "2. On P16-C1 and P16-C2 all policies reach identical-class mass 1.0000; on P16-C3 `observational` (0.4994) and `parameter`/`effect` (0.6666) fail to separate all non-identical candidates while `graph` (0.9972) and `random` (0.9914) do.",
        "3. `graph` (§267) achieves the highest §267 bound `L` and `effect` (§268) achieves the lowest surrogate variance `v` across all three cases.",
        "4. On realized 5-seed Effect SE, `effect` does not beat `random` on P16-C1 (0.0634 vs 0.0199) or P16-C3 (0.0184 vs 0.0125), `graph` does not beat `random` on P16-C1 or P16-C2, and `parameter` does not beat `random` on P16-C3.",
        "5. `P16-C4` and `P16-C6` (held-out) and `P16-C5` (nonlinear) are not run here.",
    ]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
