"""P16 W95 graph identification with unknown weights: §286 rate allocation (#2012)."""
from __future__ import annotations

import argparse
from collections import Counter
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
from torchoed.causal import _pooled_graph_kl, graph_kl_rates, graph_posterior, graph_rate_allocation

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
    true_adj, K = cands[0], int(cands.shape[0])
    menu, M = [()] + [(j,) for j in range(q)], q + 1
    phi = "tanh" if cid == "P16-C5" else "identity"
    prior = torch.full((K,), 1.0 / K, dtype=DT)
    bal_w = torch.full((M,), 1.0 / M, dtype=DT)
    n1, n2 = n // 2, n - (n // 2)
    obs_T = [()] * n
    rnd_T = _expand_targets(menu, _largest_remainder(bal_w, n))
    pols = ("observational", "random", "rate_oracle", "rate_two_stage")
    raw = {p: {"mass": [], "map": [], "lbf": []} for p in pols}
    diag = {p: {"drop_hist": Counter(), "fallback": 0} for p in ("rate_oracle", "rate_two_stage")}
    oracle_sg_dropped: list[int] = []

    for seed in range(n_seeds):
        W_true = torch.zeros((q, q), dtype=DT)
        W_true[true_adj] = torch.randn(int(true_adj.sum().item()), generator=torch.Generator().manual_seed(seed), dtype=DT)
        Z = torch.randn((n, q), generator=torch.Generator().manual_seed(10_000 + seed), dtype=DT)

        w_ora, sg_drop, n_drop, fb = _rate_weights(W_true, 0, cands, sigma, menu, phi)
        oracle_sg_dropped = sg_drop
        diag["rate_oracle"]["drop_hist"][str(n_drop)] += 1
        diag["rate_oracle"]["fallback"] += int(fb)
        ora_T = _expand_targets(menu, _largest_remainder(w_ora, n))

        T1 = [()] * n1
        X1 = _sample_from_noise(W_true, sigma, order, T1, Z[:n1], phi)
        map_idx = int(torch.argmax(graph_posterior(X1, T1, cands, sigma, tau=1.0, phi=phi, prior=prior)["posterior"]).item())
        W_hat = _posterior_mean_weights(X1, T1, cands[map_idx], sigma, tau=1.0, phi=phi)
        w_ts, _, n_drop_ts, fb_ts = _rate_weights(W_hat, map_idx, cands, sigma, menu, phi)
        diag["rate_two_stage"]["drop_hist"][str(n_drop_ts)] += 1
        diag["rate_two_stage"]["fallback"] += int(fb_ts)
        ts_T = T1 + _expand_targets(menu, _largest_remainder(w_ts, n2))

        for p, T in (("observational", obs_T), ("random", rnd_T), ("rate_oracle", ora_T), ("rate_two_stage", ts_T)):
            X = _sample_from_noise(W_true, sigma, order, T, Z, phi)
            res = graph_posterior(X, T, cands, sigma, tau=1.0, phi=phi, prior=prior)
            post, lm = res["posterior"], res["log_marginal"]
            raw[p]["mass"].append(float(post[0].item()))
            raw[p]["map"].append(1.0 if int(torch.argmax(post).item()) == 0 else 0.0)
            raw[p]["lbf"].append(float(lm[0].item() - lm[1:].max().item()))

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
            "mean_log_bf": round(bm, 4), "log_bf_se": round(bs, 4),
        })
    return {
        "case": cid, "q": q, "budget_n": n, "phi": phi,
        "oracle_supergraph_dropped_indices": oracle_sg_dropped,
        "filter_diagnostics": {k: {"dropped_counts_hist": dict(sorted(v["drop_hist"].items())), "fallback_count": v["fallback"]} for k, v in diag.items()},
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    opts = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    results = [run_case(c, opts.seeds) for c in p16_cases() if c["id"] in ALLOWED]
    wall = round(time.perf_counter() - t0, 3)
    meta = {
        "cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
        "torch": torch.__version__, "threads": 1, "seeds": f"0-{opts.seeds - 1}", "n_seeds": opts.seeds,
        "max_iter": 200, "rate_threshold": RATE_MIN,
        "library_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "command": " ".join([".venv\\Scripts\\python.exe", "reports/p16-graph-rate/run.py"] + sys.argv[1:]),
        "wall_seconds": wall,
    }
    if not opts.dry_run:
        (ROOT / "results.json").write_text(json.dumps({"meta": meta, "cases": results}, indent=2) + "\n", encoding="utf-8")
    for c in results:
        print(f"=== {c['case']} ({c['phi']}, n={c['budget_n']}, sg_drop={c['oracle_supergraph_dropped_indices']}, diag={c['filter_diagnostics']}) ===")
        for r in c["rows"]:
            print(f"  {r['policy']:15s} mass={r['true_mass_mean']:.4f}+/-{r['true_mass_se']:.4f} map={r['map_true_rate']:.2f} z_rnd={r['paired_z_vs_random']:+.2f} z_obs={r['paired_z_vs_obs']:+.2f} lbf={r['mean_log_bf']:+.2f}")
    print(f"Wall: {wall}s (n_seeds={opts.seeds})")


if __name__ == "__main__":
    main()
