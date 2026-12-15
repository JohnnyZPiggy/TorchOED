"""P16 W95 surrogate vs exact graph information on small discrete causal models (#1936)."""
from __future__ import annotations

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

from torchoed.causal_budget import budgeted_allocation, discrete_graph_information

ROOT, DT = Path(__file__).resolve().parent, torch.float64
GRAPHS = [
    {0: (), 1: (0,), 2: (1,)},
    {0: (1,), 1: (), 2: (1,)},
    {0: (1,), 1: (2,), 2: ()},
    {0: (), 1: (0, 2), 2: ()},
    {0: (), 1: (0,), 2: ()},
    {0: (), 1: (), 2: ()},
]
TARGETS = [(), (0,), (1,), (2,)]
CELLS = [((1, 1, 1, 1), 4), ((1, 1, 1, 1), 6), ((1, 1, 1, 1), 8),
         ((1, 2, 2, 2), 4), ((1, 2, 2, 2), 6), ((1, 2, 2, 2), 8)]


def _build_tables(seed: int) -> list[list[torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    u = 0.1 + 0.8 * torch.rand(5, generator=g, dtype=DT)
    p0 = torch.tensor([1.0 - u[0], u[0]], dtype=DT)
    p1 = torch.tensor([[1.0 - u[1], u[1]], [1.0 - u[2], u[2]]], dtype=DT)
    p2 = torch.tensor([[1.0 - u[3], u[3]], [1.0 - u[4], u[4]]], dtype=DT)
    joint = p0[:, None, None] * p1[:, :, None] * p2[None, :, :]
    tables = []
    for pa in GRAPHS:
        cpts = []
        for j in range(3):
            keep = set(pa[j]) | {j}
            drop_pa = tuple(d for d in range(3) if d not in pa[j])
            drop_j = tuple(d for d in range(3) if d not in keep)
            marg_pa = joint.sum(dim=drop_pa, keepdim=True) if pa[j] else torch.ones((1, 1, 1), dtype=DT)
            marg_j = joint.sum(dim=drop_j, keepdim=True) if drop_j else joint
            cpts.append(marg_j / marg_pa)
        row = []
        for T in TARGETS:
            p = torch.ones((2, 2, 2), dtype=DT)
            for j in range(3):
                p = p * (0.5 if j in T else cpts[j])
            row.append(p.reshape(8))
        tables.append(row)
    return tables


def _surrogate_objective(tables: list[list[torch.Tensor]], prior: torch.Tensor):
    K, M = len(tables), len(TARGETS)
    b_t = torch.zeros((K, K, M), dtype=DT)
    for t in range(M):
        P = torch.stack([tables[k][t] for k in range(K)], dim=0).sqrt()
        b_t[:, :, t] = -(P @ P.T).clamp(1e-300, 1.0).log()
    log_pi = prior.log()
    def _eval(n: torch.Tensor) -> tuple[float, torch.Tensor]:
        z = -torch.einsum("klt,t->kl", b_t, n) + log_pi[None, :]
        return -(prior * torch.logsumexp(z, dim=1)).sum().item(), torch.einsum("k,kl,klt->t", prior, torch.softmax(z, dim=1), b_t)
    return _eval


def _maximal_allocs(costs: tuple[int, ...], budget: int) -> list[tuple[int, ...]]:
    c0, c1, c2, c3 = costs
    out = []
    for n1 in range(budget // c1 + 1):
        for n2 in range((budget - c1 * n1) // c2 + 1):
            for n3 in range((budget - c1 * n1 - c2 * n2) // c3 + 1):
                rem = budget - c1 * n1 - c2 * n2 - c3 * n3
                n0 = rem // c0
                if rem - n0 * c0 < min(costs):
                    out.append((n0, n1, n2, n3))
    return out


def _stats(vals: list[float]) -> dict[str, float]:
    return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    prior = torch.full((len(GRAPHS),), 1.0 / len(GRAPHS), dtype=DT)
    all_tables = [_build_tables(1600 + r) for r in range(100)]
    cells_out, worst = [], None
    for costs, budget in CELLS:
        allocs = _maximal_allocs(costs, budget)
        max_terms = max(math.prod(math.comb(nt + 7, 7) for nt in a) for a in allocs)
        if max_terms > 1_000_000:
            cells_out.append({"costs": list(costs), "budget": budget, "status": "NOT_RUN",
                              "n_allocs": len(allocs), "max_count_vectors": max_terms})
            continue
        c_vec = torch.tensor(costs, dtype=DT)
        ratios, obs_ratios, rand_ratios, l_over_i, losses, best_hits = [], [], [], [], [], 0
        for r, tables in enumerate(all_tables):
            obj = _surrogate_objective(tables, prior)
            res = budgeted_allocation(obj, c_vec, float(budget))
            surr_a = tuple(int(x) for x in res["counts"].tolist())
            exact = {a: discrete_graph_information(tables, prior, torch.tensor(a)) for a in allocs}
            best_a = max(allocs, key=lambda a: exact[a])
            best_I, surr_I = exact[best_a], exact[surr_a]
            obs_I, rand_I = exact[(budget // costs[0], 0, 0, 0)], sum(exact.values()) / len(allocs)
            ratio = surr_I / best_I
            ratios.append(ratio)
            obs_ratios.append(obs_I / best_I)
            rand_ratios.append(rand_I / best_I)
            l_over_i.append(float(res["value"]) / surr_I)
            losses.append(float(res["loss"]))
            if surr_I >= best_I - 1e-12:
                best_hits += 1
            if worst is None or ratio < worst["ratio"]:
                worst = {"ratio": ratio, "replicate": r, "costs": list(costs), "budget": budget,
                         "surrogate_alloc": list(surr_a), "best_alloc": list(best_a),
                         "surrogate_I": surr_I, "best_I": best_I, "surrogate_loss": float(res["loss"])}
        cells_out.append({
            "costs": list(costs), "budget": budget, "status": "PASS", "n_allocs": len(allocs),
            "max_count_vectors": max_terms, "best_count": best_hits, "best_rate": best_hits / 100.0,
            "surrogate_ratio": _stats(ratios), "obs_ratio": _stats(obs_ratios),
            "random_ratio": _stats(rand_ratios), "L_over_I": _stats(l_over_i), "loss": _stats(losses),
        })
    out = {
        "environment": {
            "cpu": platform.processor(), "python": platform.python_version(),
            "torch": torch.__version__, "threads": 1, "replicates": 100, "wall_seconds": time.perf_counter() - t0,
        },
        "cells": cells_out, "worst_ratio": worst,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
