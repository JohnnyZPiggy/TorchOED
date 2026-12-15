"""Freeze six simulated causal OED benchmark cases (P16-C1..C6) before selection code."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch

FROZEN = "2026-12-15"
D = torch.float64
MANIFEST = Path(__file__).with_name("cases.json")
SPECS = (
    ("P16-C1", 5, "linear-Gaussian", 1601, 50, False),
    ("P16-C2", 5, "linear-Gaussian", 1602, 200, False),
    ("P16-C3", 8, "linear-Gaussian", 1603, 100, False),
    ("P16-C4", 12, "linear-Gaussian", 1604, 200, True),
    ("P16-C5", 5, "nonlinear-additive-tanh", 1605, 100, False),
    ("P16-C6", 8, "nonlinear-additive-tanh", 1606, 200, True),
)


def _tensor_sha256(t: torch.Tensor) -> str:
    assert sys.byteorder == "little" and t.device.type == "cpu"
    t = t.contiguous()
    return hashlib.sha256(ctypes.string_at(t.data_ptr(), t.nbytes)).hexdigest()


def _topo_order(adj: torch.Tensor) -> list[int] | None:
    q = int(adj.shape[0])
    indeg = adj.sum(dim=1).to(torch.int64).tolist()
    order, queue = [], [i for i in range(q) if indeg[i] == 0]
    while queue:
        u = queue.pop(0)
        order.append(u)
        for v in torch.nonzero(adj[:, u], as_tuple=False).flatten().tolist():
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return order if len(order) == q else None


def _int_cov(B: torch.Tensor, sigma: torch.Tensor, targets: list[int]) -> torch.Tensor:
    B_t, var = B.clone(), sigma.square().clone()
    if targets:
        B_t[targets], var[targets] = 0.0, 1.0
    inv = torch.linalg.inv(torch.eye(B.shape[0], dtype=D) - B_t)
    return (inv * var[None, :]) @ inv.T


def _fit_candidate_linear(adj: torch.Tensor, sigma_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = int(adj.shape[0])
    B_c, var_c = torch.zeros((q, q), dtype=D), torch.empty(q, dtype=D)
    for j in range(q):
        pa = torch.nonzero(adj[j], as_tuple=False).flatten()
        if pa.numel() == 0:
            var_c[j] = sigma_obs[j, j]
        else:
            w = torch.linalg.solve(sigma_obs[pa][:, pa], sigma_obs[pa, j])
            B_c[j, pa], var_c[j] = w, (sigma_obs[j, j] - (sigma_obs[j, pa] @ w)).clamp_min(1e-15)
    return B_c, var_c.sqrt()


def _longest_path_pair(adj: torch.Tensor, order: list[int]) -> tuple[int, int, int]:
    q, best = int(adj.shape[0]), (-1, 0, 0)
    for src in range(q):
        dist = [-1] * q
        dist[src] = 0
        for u in order:
            if dist[u] >= 0:
                for v in torch.nonzero(adj[:, u], as_tuple=False).flatten().tolist():
                    dist[v] = max(dist[v], dist[u] + 1)
        for dst in range(q):
            if dist[dst] > 0:
                best = max(best, (dist[dst], -src, -dst))
    return -best[1], -best[2], best[0]


def _build_case(case_id: str, q: int, scm: str, seed: int, budget_n: int, held_out: bool) -> dict:
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(q, generator=g).tolist()
    p_edge = 2.0 / (q - 1)
    adj = torch.zeros((q, q), dtype=torch.int64)
    for a in range(q):
        for b in range(a + 1, q):
            if float(torch.rand((), generator=g, dtype=D).item()) < p_edge:
                adj[order[b], order[a]] = 1
    assert int(adj.sum().item()) > 0, f"{case_id}: empty DAG"

    signs = torch.where(torch.rand((q, q), generator=g, dtype=D) < 0.5, -1.0, 1.0)
    mags = 0.5 + torch.rand((q, q), generator=g, dtype=D)
    B = adj.to(D) * signs * mags
    sigma = 0.5 + torch.rand(q, generator=g, dtype=D)

    # Candidate family: true DAG + 7 distinct single-edge acyclic perturbations (reverse, delete, add).
    cands = [adj]
    seen = {tuple(adj.flatten().tolist())}
    while len(cands) < 8:
        op = int(torch.randint(0, 3, (1,), generator=g).item())
        cur = adj.clone()
        edges = torch.nonzero(cur, as_tuple=False)
        if op == 0 and edges.shape[0] > 0:  # reverse
            j, k = edges[int(torch.randint(0, edges.shape[0], (1,), generator=g).item())].tolist()
            cur[j, k], cur[k, j] = 0, 1
        elif op == 1 and edges.shape[0] > 0:  # delete
            j, k = edges[int(torch.randint(0, edges.shape[0], (1,), generator=g).item())].tolist()
            cur[j, k] = 0
        else:  # add
            non_edges = torch.nonzero((cur == 0) & ~torch.eye(q, dtype=torch.bool), as_tuple=False)
            j, k = non_edges[int(torch.randint(0, non_edges.shape[0], (1,), generator=g).item())].tolist()
            cur[j, k] = 1
        key = tuple(cur.flatten().tolist())
        if key not in seen and _topo_order(cur) is not None:
            seen.add(key)
            cands.append(cur)

    src, dst, path_len = _longest_path_pair(adj, order)
    is_linear = scm == "linear-Gaussian"
    sigma_obs = _int_cov(B, sigma, []) if is_linear else None
    total_effect = round(float(torch.linalg.inv(torch.eye(q, dtype=D) - B)[dst, src].item()), 10) if is_linear else None

    candidates = []
    for c_adj in cands:
        cand: dict = {"adj": c_adj}
        if is_linear:
            B_c, sig_c = _fit_candidate_linear(c_adj, sigma_obs)
            cand.update(B=B_c, sigma=sig_c)
        candidates.append(cand)

    return {
        "id": case_id, "q": q, "scm": scm, "seed": seed, "budget_n": budget_n, "held_out": held_out,
        "topological_order": order, "adj": adj, "B": B, "sigma": sigma,
        "effect_pair": {"source": src, "target": dst, "path_length": path_len, "true_total_effect": total_effect},
        "candidates": candidates,
    }


def cases():
    for spec in SPECS:
        yield _build_case(*spec)


def record(case: dict) -> dict:
    q, adj, B, sigma, is_linear = case["q"], case["adj"], case["B"], case["sigma"], case["scm"] == "linear-Gaussian"
    menu = [[]] + [[j] for j in range(q)]
    true_covs = [_int_cov(B, sigma, t) for t in menu] if is_linear else None
    cand_rows = []
    for idx, cand in enumerate(case["candidates"]):
        c_adj = cand["adj"]
        row: dict = {"index": idx, "is_true": idx == 0, "prior": 0.125, "adj_sha256": _tensor_sha256(c_adj),
                     "edges": [[int(k), int(j)] for j, k in torch.nonzero(c_adj, as_tuple=False).tolist()]}
        if is_linear:
            B_c, sig_c = cand["B"], cand["sigma"]
            row.update(
                observationally_equivalent=bool((_int_cov(B_c, sig_c, []) - true_covs[0]).abs().max().item() <= 1e-10),
                interventionally_identical=all(
                    bool((_int_cov(B_c, sig_c, t) - true_covs[i]).abs().max().item() <= 1e-10) for i, t in enumerate(menu)
                ),
            )
        else:
            row["interventionally_identical"] = None
        cand_rows.append(row)
    return {
        "id": case["id"], "q": q, "scm": case["scm"], "seed": case["seed"], "budget_n": case["budget_n"],
        "held_out": case["held_out"], "intervention_menu": menu, "intervention_std": 1.0,
        "topological_order": case["topological_order"],
        "true_edges": [[int(k), int(j)] for j, k in torch.nonzero(adj, as_tuple=False).tolist()],
        "tensors_sha256": {"adj": _tensor_sha256(adj), "B": _tensor_sha256(B), "sigma": _tensor_sha256(sigma)},
        "effect_pair": case["effect_pair"], "candidates": cand_rows,
    }


def build_manifest() -> dict:
    return {"frozen": FROZEN, "torch_version": torch.__version__, "platform": platform.platform(),
            "simulation_seeds": [0, 1, 2, 3, 4], "cases": [record(case) for case in cases()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    data = build_manifest()
    if opts.check:
        saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if saved["frozen"] != data["frozen"] or saved["cases"] != data["cases"]:
            raise SystemExit("Frozen P16 case manifest differs")
        print(f"Verified {len(data['cases'])} frozen P16 cases on {platform.platform()}")
    else:
        MANIFEST.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {MANIFEST} ({len(data['cases'])} cases)")
