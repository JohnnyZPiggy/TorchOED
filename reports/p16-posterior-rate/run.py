"""P16 W95 / RQ2: §300 posterior-robust two-stage rate allocation vs MAP plug-in (#2101)."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.p16.cases import cases as p16_cases
from torchoed.causal import (
    _pooled_graph_kl,
    graph_kl_rates,
    graph_posterior,
    graph_posterior_rate_allocation,
    graph_rate_allocation,
)

ROOT, DT = Path(__file__).resolve().parent, torch.float64
ALLOWED = ("P16-C1", "P16-C2", "P16-C3", "P16-C5")
RATE_MIN = 0.005


def _largest_remainder(weights: torch.Tensor, n: int) -> list[int]:
    scaled = [float(w) * n for w in weights.tolist()]
    floors = [int(math.floor(x)) for x in scaled]
    rem = n - sum(floors)
    for i in sorted(range(len(scaled)), key=lambda idx: (-(scaled[idx] - floors[idx]), idx))[:rem]:
        floors[i] += 1
    return floors


def _expand_targets(menu: list[tuple[int, ...]], counts: list[int]) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for t, c in zip(menu, counts):
        out.extend([t] * c)
    return out


def _sample_from_noise(W: torch.Tensor, sigma: torch.Tensor, order: list[int],
                       targets: list[tuple[int, ...]], Z: torch.Tensor, phi: str) -> torch.Tensor:
    n, q = Z.shape
    X = torch.zeros((n, q), dtype=DT)
    is_tanh = phi == "tanh"
    for r, T in enumerate(targets):
        for j in order:
            if j in T:
                X[r, j] = Z[r, j]
            else:
                z_prev = torch.tanh(X[r]) if is_tanh else X[r]
                X[r, j] = (W[j] @ z_prev) + sigma[j] * Z[r, j]
    return X


def _posterior_mean_weights(X: torch.Tensor, targets: list[tuple[int, ...]], adj: torch.Tensor,
                            sigma: torch.Tensor, tau: float, phi: str) -> torch.Tensor:
    n, q = X.shape
    Z = torch.tanh(X) if phi == "tanh" else X
    W = torch.zeros((q, q), dtype=DT)
    targeted = torch.zeros((n, q), dtype=torch.bool)
    for r, T in enumerate(targets):
        if T:
            targeted[r, list(T)] = True
    inv_t2 = 1.0 / (tau * tau)
    for j in range(q):
        pa = torch.nonzero(adj[j], as_tuple=False).flatten()
        R = torch.nonzero(~targeted[:, j], as_tuple=False).flatten()
        if pa.numel() == 0 or R.numel() == 0:
            continue
        F, y, inv_s2 = Z[R][:, pa], X[R, j], 1.0 / float(sigma[j].item() ** 2)
        A = inv_t2 * torch.eye(int(pa.numel()), dtype=DT) + inv_s2 * (F.T @ F)
        W[j, pa] = torch.linalg.solve(A, inv_s2 * (F.T @ y))
    return W


def _posterior_weight_dist(X: torch.Tensor, targets: list[tuple[int, ...]], adj: torch.Tensor,
                           sigma: torch.Tensor, tau: float, phi: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Conjugate weight posterior (mean (q, q), block-diagonal cov (e, e)) in torch.nonzero(adj) order."""
    n, q = X.shape
    Z = torch.tanh(X) if phi == "tanh" else X
    targeted = torch.zeros((n, q), dtype=torch.bool)
    for r, T in enumerate(targets):
        if T:
            targeted[r, list(T)] = True
    inv_t2 = 1.0 / (tau * tau)
    e_total = int(adj.sum().item())
    W_mean = torch.zeros((q, q), dtype=DT)
    cov = torch.zeros((e_total, e_total), dtype=DT)
    off = 0
    for j in range(q):
        pa = torch.nonzero(adj[j], as_tuple=False).flatten()
        k = int(pa.numel())
        if k == 0:
            continue
        R = torch.nonzero(~targeted[:, j], as_tuple=False).flatten()
        if R.numel() == 0:
            cov[off:off + k, off:off + k] = (tau * tau) * torch.eye(k, dtype=DT)
        else:
            F, y, inv_s2 = Z[R][:, pa], X[R, j], 1.0 / float(sigma[j].item() ** 2)
            A = inv_t2 * torch.eye(k, dtype=DT) + inv_s2 * (F.T @ F)
            W_mean[j, pa] = torch.linalg.solve(A, inv_s2 * (F.T @ y))
            cov[off:off + k, off:off + k] = torch.linalg.inv(A)
        off += k
    return W_mean, cov


def _rate_weights(W: torch.Tensor, ref_idx: int, cands: torch.Tensor, sigma: torch.Tensor,
                  menu: list[tuple[int, ...]], phi: str) -> tuple[torch.Tensor, list[int], int, bool]:
    ref_adj, K, M = cands[ref_idx], int(cands.shape[0]), len(menu)
    ref_e = int(ref_adj.sum().item())
    sg_drop = [k for k in range(K) if k != ref_idx and bool(((cands[k] & ref_adj) == ref_adj).all()) and int(cands[k].sum().item()) > ref_e]
    keep = [k for k in range(K) if k != ref_idx and k not in sg_drop]
    bal = torch.full((M,), 1.0 / M, dtype=DT)
    draws = 20_000 if phi == "tanh" else 0
    if keep:
        gen = torch.Generator().manual_seed(286) if phi == "tanh" else None
        out = graph_kl_rates(W, ref_adj, cands[keep], sigma, menu, phi=phi, kappa=1.0, draws=draws, generator=gen)
        u_rates, _ = _pooled_graph_kl(out["moments"], menu, sigma, bal)
        keep = [k for k, r in zip(keep, u_rates.tolist()) if r >= RATE_MIN]
    dropped = (K - 1) - len(keep)
    if not keep:
        return bal, sg_drop, dropped, True
    try:
        gen = torch.Generator().manual_seed(286) if phi == "tanh" else None
        w = graph_rate_allocation(W, ref_adj, cands[keep], sigma, menu, phi=phi, kappa=1.0,
                                  draws=draws, generator=gen, max_iter=200)["weights"]
        return w, sg_drop, dropped, False
    except ValueError:
        return bal, sg_drop, dropped, True


def _posterior_rate_weights(X1: torch.Tensor, T1: list[tuple[int, ...]], cands: torch.Tensor,
                            sigma: torch.Tensor, menu: list[tuple[int, ...]], phi: str,
                            prior: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
    M = len(menu)
    bal = torch.full((M,), 1.0 / M, dtype=DT)
    post0 = graph_posterior(X1, T1, cands, sigma, tau=1.0, phi=phi, prior=prior)["posterior"]
    kept = torch.nonzero(post0 >= 1e-3, as_tuple=False).flatten()
    if kept.numel() < 2:
        return bal, int(kept.numel()), True
    post = post0[kept] / post0[kept].sum()
    means, covs = [], []
    for a in kept.tolist():
        m_a, c_a = _posterior_weight_dist(X1, T1, cands[a], sigma, tau=1.0, phi=phi)
        means.append(m_a)
        covs.append(c_a)
    draws = 10_000 if phi == "tanh" else 0
    try:
        w = graph_posterior_rate_allocation(
            cands[kept], post, torch.stack(means, dim=0), covs, sigma, menu,
            phi=phi, kappa=1.0, weight_draws=8, draws=draws,
            generator=torch.Generator().manual_seed(300), max_iter=200,
        )["weights"]
        return w, int(kept.numel()), False
    except ValueError:
        return bal, int(kept.numel()), True


def _run_seed(args: tuple) -> dict:
    cid, q, n, sigma_list, order, cands_list, seed = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    sigma = torch.tensor(sigma_list, dtype=DT)
    cands = torch.tensor(cands_list, dtype=torch.bool)
    true_adj, K = cands[0], int(cands.shape[0])
    menu, M = [()] + [(j,) for j in range(q)], q + 1
    phi = "tanh" if cid == "P16-C5" else "identity"
    prior = torch.full((K,), 1.0 / K, dtype=DT)
    bal_w = torch.full((M,), 1.0 / M, dtype=DT)
    n1, n2 = n // 2, n - (n // 2)
    obs_T = [()] * n
    rnd_T = _expand_targets(menu, _largest_remainder(bal_w, n))

    W_true = torch.zeros((q, q), dtype=DT)
    W_true[true_adj] = torch.randn(int(true_adj.sum().item()), generator=torch.Generator().manual_seed(seed), dtype=DT)
    Z = torch.randn((n, q), generator=torch.Generator().manual_seed(10_000 + seed), dtype=DT)

    w_ora, sg_drop, n_drop, fb = _rate_weights(W_true, 0, cands, sigma, menu, phi)
    ora_T = _expand_targets(menu, _largest_remainder(w_ora, n))

    T1 = [()] * n1
    X1 = _sample_from_noise(W_true, sigma, order, T1, Z[:n1], phi)
    map_idx = int(torch.argmax(graph_posterior(X1, T1, cands, sigma, tau=1.0, phi=phi, prior=prior)["posterior"]).item())
    W_hat = _posterior_mean_weights(X1, T1, cands[map_idx], sigma, tau=1.0, phi=phi)
    w_ts, _, n_drop_ts, fb_ts = _rate_weights(W_hat, map_idx, cands, sigma, menu, phi)
    ts_T = T1 + _expand_targets(menu, _largest_remainder(w_ts, n2))

    w_pr, n_kept_pr, fb_pr = _posterior_rate_weights(X1, T1, cands, sigma, menu, phi, prior)
    pr_T = T1 + _expand_targets(menu, _largest_remainder(w_pr, n2))

    metrics = {}
    for p, T in (
        ("observational", obs_T),
        ("random", rnd_T),
        ("rate_oracle", ora_T),
        ("rate_two_stage", ts_T),
        ("posterior_rate_two_stage", pr_T),
    ):
        X = _sample_from_noise(W_true, sigma, order, T, Z, phi)
        res = graph_posterior(X, T, cands, sigma, tau=1.0, phi=phi, prior=prior)
        post, lm = res["posterior"], res["log_marginal"]
        metrics[p] = {
            "mass": float(post[0].item()),
            "map": 1.0 if int(torch.argmax(post).item()) == 0 else 0.0,
            "lbf": float(lm[0].item() - lm[1:].max().item()),
        }
    return {
        "seed": seed,
        "metrics": metrics,
        "sg_drop": sg_drop,
        "n_drop_ora": n_drop,
        "fb_ora": int(fb),
        "n_drop_ts": n_drop_ts,
        "fb_ts": int(fb_ts),
        "n_kept_pr": n_kept_pr,
        "fb_pr": int(fb_pr),
        "cpu_s": time.perf_counter() - t0,
    }


def _mean_se(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / ((len(xs) - 1) * len(xs)))


def _paired_z(a: list[float], b: list[float]) -> float:
    m, se = _mean_se([x - y for x, y in zip(a, b)])
    return 0.0 if se == 0.0 else m / se


def run_case(case: dict, n_seeds: int, workers: int) -> tuple[dict, float]:
    cid, q, n = case["id"], int(case["q"]), int(case["budget_n"])
    sigma_list = case["sigma"].to(DT).tolist()
    order = list(case["topological_order"])
    cands_list = torch.stack([c["adj"].bool() for c in case["candidates"]], dim=0).tolist()
    phi = "tanh" if cid == "P16-C5" else "identity"
    tasks = [(cid, q, n, sigma_list, order, cands_list, s) for s in range(n_seeds)]
    if workers <= 1:
        seed_outs = [_run_seed(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            seed_outs = list(ex.map(_run_seed, tasks))
    seed_outs.sort(key=lambda d: d["seed"])

    pols = ("observational", "random", "rate_oracle", "rate_two_stage", "posterior_rate_two_stage")
    raw = {p: {"mass": [], "map": [], "lbf": []} for p in pols}
    diag = {
        "rate_oracle": {"drop_hist": Counter(), "fallback": 0},
        "rate_two_stage": {"drop_hist": Counter(), "fallback": 0},
        "posterior_rate_two_stage": {"kept_hist": Counter(), "fallback": 0},
    }
    oracle_sg_dropped: list[int] = []
    cpu_sum = 0.0
    for out in seed_outs:
        cpu_sum += out["cpu_s"]
        oracle_sg_dropped = out["sg_drop"]
        diag["rate_oracle"]["drop_hist"][str(out["n_drop_ora"])] += 1
        diag["rate_oracle"]["fallback"] += out["fb_ora"]
        diag["rate_two_stage"]["drop_hist"][str(out["n_drop_ts"])] += 1
        diag["rate_two_stage"]["fallback"] += out["fb_ts"]
        diag["posterior_rate_two_stage"]["kept_hist"][str(out["n_kept_pr"])] += 1
        diag["posterior_rate_two_stage"]["fallback"] += out["fb_pr"]
        for p in pols:
            raw[p]["mass"].append(out["metrics"][p]["mass"])
            raw[p]["map"].append(out["metrics"][p]["map"])
            raw[p]["lbf"].append(out["metrics"][p]["lbf"])

    rows = []
    for p in pols:
        mm, ms = _mean_se(raw[p]["mass"])
        bm, bs = _mean_se(raw[p]["lbf"])
        rows.append({
            "case": cid, "phi": phi, "policy": p,
            "true_mass_mean": round(mm, 6), "true_mass_se": round(ms, 6),
            "map_true_rate": round(sum(raw[p]["map"]) / n_seeds, 4),
            "paired_z_vs_random": round(_paired_z(raw[p]["mass"], raw["random"]["mass"]), 3) if p != "random" else 0.0,
            "paired_z_vs_obs": round(_paired_z(raw[p]["mass"], raw["observational"]["mass"]), 3) if p != "observational" else 0.0,
            "paired_z_vs_rate_two_stage": round(_paired_z(raw[p]["mass"], raw["rate_two_stage"]["mass"]), 3) if p != "rate_two_stage" else 0.0,
            "mean_log_bf": round(bm, 4), "log_bf_se": round(bs, 4),
        })
    return {
        "case": cid, "q": q, "budget_n": n, "phi": phi,
        "oracle_supergraph_dropped_indices": oracle_sg_dropped,
        "filter_diagnostics": {
            "rate_oracle": {"dropped_counts_hist": dict(sorted(diag["rate_oracle"]["drop_hist"].items())), "fallback_count": diag["rate_oracle"]["fallback"]},
            "rate_two_stage": {"dropped_counts_hist": dict(sorted(diag["rate_two_stage"]["drop_hist"].items())), "fallback_count": diag["rate_two_stage"]["fallback"]},
            "posterior_rate_two_stage": {"kept_counts_hist": dict(sorted(diag["posterior_rate_two_stage"]["kept_hist"].items())), "fallback_count": diag["posterior_rate_two_stage"]["fallback"]},
        },
        "rows": rows,
    }, cpu_sum


def _verify_worker_invariance(cases_list: list[dict]) -> None:
    for c in cases_list:
        r1, _ = run_case(c, 2, workers=1)
        r2, _ = run_case(c, 2, workers=2)
        assert r1["rows"] == r2["rows"], f"worker mismatch on {c['id']}: {r1['rows']} vs {r2['rows']}"
    print("Worker-invariance check PASS (seeds 0-1, workers=1 vs workers=2 identical across all 4 cases).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check-workers", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    opts = ap.parse_args()
    torch.set_num_threads(1)
    selected = [c for c in p16_cases() if c["id"] in ALLOWED]
    if opts.check_workers:
        _verify_worker_invariance(selected)
        return
    t0 = time.perf_counter()
    results = []
    cpu_total = 0.0
    for c in selected:
        res, c_cpu = run_case(c, opts.seeds, opts.workers)
        results.append(res)
        cpu_total += c_cpu
    wall = round(time.perf_counter() - t0, 3)
    meta = {
        "cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
        "torch": torch.__version__, "threads_per_worker": 1, "workers": opts.workers,
        "seeds": f"0-{opts.seeds - 1}", "n_seeds": opts.seeds,
        "max_iter": 200, "rate_threshold": RATE_MIN,
        "library_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "command": " ".join([".venv\\Scripts\\python.exe", "reports/p16-posterior-rate/run.py"] + sys.argv[1:]),
        "wall_seconds": wall,
        "summed_per_seed_cpu_seconds": round(cpu_total, 3),
    }
    if not opts.dry_run:
        (ROOT / "results.json").write_text(json.dumps({"meta": meta, "cases": results}, indent=2) + "\n", encoding="utf-8")
    for c in results:
        print(f"=== {c['case']} ({c['phi']}, n={c['budget_n']}, diag={c['filter_diagnostics']}) ===")
        for r in c["rows"]:
            print(f"  {r['policy']:24s} mass={r['true_mass_mean']:.4f}+/-{r['true_mass_se']:.4f} map={r['map_true_rate']:.2f} z_rnd={r['paired_z_vs_random']:+.2f} z_obs={r['paired_z_vs_obs']:+.2f} z_ts={r['paired_z_vs_rate_two_stage']:+.2f} lbf={r['mean_log_bf']:+.2f}")
    print(f"Wall: {wall}s | Summed per-seed CPU: {round(cpu_total, 3)}s (workers={opts.workers}, n_seeds={opts.seeds})")


if __name__ == "__main__":
    main()
