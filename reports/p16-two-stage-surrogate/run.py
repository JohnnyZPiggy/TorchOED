"""P16 W95 / S RQ2: two-stage posterior-prior Bhattacharyya surrogate (§296) vs §286 rate on C1–C3 (#2076)."""
from __future__ import annotations

import argparse, json, math, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.p16.cases import cases as p16_cases
from torchoed.causal import (
    _pooled_graph_kl, graph_allocation, graph_information_bounds, graph_kl_rates,
    graph_posterior, graph_rate_allocation, scm_covariances,
)

ROOT, DT = Path(__file__).resolve().parent, torch.float64
ALLOWED, RATE_MIN = ("P16-C1", "P16-C2", "P16-C3"), 0.005


def _largest_remainder(weights: torch.Tensor, n: int) -> list[int]:
    scaled = [float(w) * n for w in weights.tolist()]
    floors = [int(math.floor(x)) for x in scaled]
    for i in sorted(range(len(scaled)), key=lambda idx: (-(scaled[idx] - floors[idx]), idx))[: n - sum(floors)]:
        floors[i] += 1
    return floors


def _expand_targets(menu: list[tuple[int, ...]], counts: list[int]) -> list[tuple[int, ...]]:
    return [t for t, c in zip(menu, counts) for _ in range(c)]


def _sample_from_noise(W: torch.Tensor, sigma: torch.Tensor, order: list[int],
                       targets: list[tuple[int, ...]], Z: torch.Tensor) -> torch.Tensor:
    X = torch.zeros_like(Z, dtype=DT)
    for r, T in enumerate(targets):
        for j in order:
            X[r, j] = Z[r, j] if j in T else (W[j] @ X[r]) + sigma[j] * Z[r, j]
    return X


def _posterior_mean_weights(X: torch.Tensor, targets: list[tuple[int, ...]], adj: torch.Tensor,
                            sigma: torch.Tensor, tau: float) -> torch.Tensor:
    n, q = X.shape
    W, targeted = torch.zeros((q, q), dtype=DT), torch.zeros((n, q), dtype=torch.bool)
    for r, T in enumerate(targets):
        if T:
            targeted[r, list(T)] = True
    inv_t2 = 1.0 / (tau * tau)
    for j in range(q):
        pa, R = torch.nonzero(adj[j], as_tuple=False).flatten(), torch.nonzero(~targeted[:, j], as_tuple=False).flatten()
        if pa.numel() and R.numel():
            F, y, inv_s2 = X[R][:, pa], X[R, j], 1.0 / float(sigma[j].item() ** 2)
            W[j, pa] = torch.linalg.solve(inv_t2 * torch.eye(int(pa.numel()), dtype=DT) + inv_s2 * (F.T @ F), inv_s2 * (F.T @ y))
    return W


def _rate_weights(W: torch.Tensor, ref_idx: int, cands: torch.Tensor, sigma: torch.Tensor,
                  menu: list[tuple[int, ...]]) -> torch.Tensor:
    ref_adj, K, M = cands[ref_idx], int(cands.shape[0]), len(menu)
    ref_e = int(ref_adj.sum().item())
    sg_drop = {k for k in range(K) if k != ref_idx and bool(((cands[k] & ref_adj) == ref_adj).all()) and int(cands[k].sum().item()) > ref_e}
    keep, bal = [k for k in range(K) if k != ref_idx and k not in sg_drop], torch.full((M,), 1.0 / M, dtype=DT)
    if keep:
        out = graph_kl_rates(W, ref_adj, cands[keep], sigma, menu, phi="identity", kappa=1.0, draws=0)
        u_rates, _ = _pooled_graph_kl(out["moments"], menu, sigma, bal)
        keep = [k for k, r in zip(keep, u_rates.tolist()) if r >= RATE_MIN]
    if not keep:
        return bal
    try:
        return graph_rate_allocation(W, ref_adj, cands[keep], sigma, menu, phi="identity", kappa=1.0, draws=0, max_iter=200)["weights"]
    except ValueError:
        return bal


def _mean_se(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / ((len(xs) - 1) * len(xs)))


def _paired_z(a: list[float], b: list[float]) -> float:
    m, se = _mean_se([x - y for x, y in zip(a, b)])
    return 0.0 if se == 0.0 else m / se


def run_case(case: dict, n_seeds: int) -> dict:
    cid, q, n = case["id"], int(case["q"]), int(case["budget_n"])
    sigma, order = case["sigma"].to(DT), list(case["topological_order"])
    cands = torch.stack([c["adj"].bool() for c in case["candidates"]], dim=0)
    true_adj, K, menu, M = cands[0], int(cands.shape[0]), [()] + [(j,) for j in range(q)], q + 1
    prior, bal_w = torch.full((K,), 1.0 / K, dtype=DT), torch.full((M,), 1.0 / M, dtype=DT)
    n1, n2, obs_T = n // 2, n - (n // 2), [()] * n
    rnd_T = _expand_targets(menu, _largest_remainder(bal_w, n))
    pols = ("observational", "random", "rate_oracle", "rate_two_stage", "surrogate_two_stage", "surrogate_oracle")
    raw, certs, guars = {p: {"mass": [], "map": [], "lbf": []} for p in pols}, [], []

    for seed in range(n_seeds):
        W_true = torch.zeros((q, q), dtype=DT)
        W_true[true_adj] = torch.randn(int(true_adj.sum().item()), generator=torch.Generator().manual_seed(seed), dtype=DT)
        Z = torch.randn((n, q), generator=torch.Generator().manual_seed(10_000 + seed), dtype=DT)

        ora_T = _expand_targets(menu, _largest_remainder(_rate_weights(W_true, 0, cands, sigma, menu), n))
        T1 = [()] * n1
        X1 = _sample_from_noise(W_true, sigma, order, T1, Z[:n1])
        post1 = graph_posterior(X1, T1, cands, sigma, tau=1.0, phi="identity", prior=prior)["posterior"]
        map_idx = int(torch.argmax(post1).item())
        W_hat = _posterior_mean_weights(X1, T1, cands[map_idx], sigma, tau=1.0)
        ts_T = T1 + _expand_targets(menu, _largest_remainder(_rate_weights(W_hat, map_idx, cands, sigma, menu), n2))

        covs_s2 = [scm_covariances(_posterior_mean_weights(X1, T1, cands[k], sigma, tau=1.0), menu, sigma) for k in range(K)]
        c2 = _largest_remainder(graph_allocation(covs_s2, post1, float(n2))["weights"], n2)
        b2 = graph_information_bounds(covs_s2, post1, torch.tensor(c2, dtype=DT))
        certs.append(float(b2["ratio_certificate"].item()))
        guars.append(float(b2["guarantee"].item()))
        s2_T = T1 + _expand_targets(menu, c2)

        covs_so = [scm_covariances(W_true * cands[k].to(DT), menu, sigma) for k in range(K)]
        so_T = _expand_targets(menu, _largest_remainder(graph_allocation(covs_so, prior, float(n))["weights"], n))

        for p, T in zip(pols, (obs_T, rnd_T, ora_T, ts_T, s2_T, so_T)):
            X = _sample_from_noise(W_true, sigma, order, T, Z)
            res = graph_posterior(X, T, cands, sigma, tau=1.0, phi="identity", prior=prior)
            post, lm = res["posterior"], res["log_marginal"]
            raw[p]["mass"].append(float(post[0].item()))
            raw[p]["map"].append(1.0 if int(torch.argmax(post).item()) == 0 else 0.0)
            raw[p]["lbf"].append(float(lm[0].item() - lm[1:].max().item()))

    rows = []
    for p in pols:
        mm, ms = _mean_se(raw[p]["mass"])
        bm, bs = _mean_se(raw[p]["lbf"])
        rows.append({
            "case": cid, "policy": p, "true_mass_mean": round(mm, 6), "true_mass_se": round(ms, 6),
            "map_true_rate": round(sum(raw[p]["map"]) / n_seeds, 4),
            "paired_z_vs_random": round(_paired_z(raw[p]["mass"], raw["random"]["mass"]), 3) if p != "random" else 0.0,
            "paired_z_vs_obs": round(_paired_z(raw[p]["mass"], raw["observational"]["mass"]), 3) if p != "observational" else 0.0,
            "paired_z_vs_rate_two_stage": round(_paired_z(raw[p]["mass"], raw["rate_two_stage"]["mass"]), 3) if p != "rate_two_stage" else 0.0,
            "mean_log_bf": round(bm, 4), "log_bf_se": round(bs, 4),
        })
    return {
        "case": cid, "q": q, "budget_n": n, "rows": rows,
        "surrogate_two_stage_certificates": {
            "ratio_certificate_median": round(statistics.median(certs), 6),
            "ratio_certificate_min": round(min(certs), 6),
            "guarantee_mean": round(sum(guars) / len(guars), 6),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--out", type=str, default=str(ROOT / "results.json"))
    ap.add_argument("--library-sha", type=str, default="")
    opts = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    results = [run_case(c, opts.seeds) for c in p16_cases() if c["id"] in ALLOWED]
    wall = round(time.perf_counter() - t0, 3)
    sha = opts.library_sha or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {
        "cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
        "torch": torch.__version__, "threads": 1, "seeds": f"0-{opts.seeds - 1}", "n_seeds": opts.seeds,
        "library_sha": sha, "wall_seconds": wall,
        "command": " ".join([".venv\\Scripts\\python.exe", "reports/p16-two-stage-surrogate/run.py"] + sys.argv[1:]),
    }
    Path(opts.out).write_text(json.dumps({"meta": meta, "cases": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
