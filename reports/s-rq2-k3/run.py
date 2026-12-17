"""Phase S RQ2 / P16: K=3 skewed-prior regret sweep and §296 certificates (#2102)."""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import torch

from torchoed.causal import graph_information_bounds


def _allocations(T: int, N: int) -> list[tuple[int, ...]]:
    return [c for c in product(range(N + 1), repeat=T) if sum(c) == N]


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _eval_family(
    fam_idx: int,
    T: int,
    d: int,
    priors: list[float],
    budgets: list[int],
    R: int,
) -> list[dict]:
    gen = torch.Generator().manual_seed(5000 + fam_idx)
    log_lam = torch.zeros((3, T, d), dtype=torch.float64)
    log_lam[1:] = torch.empty((2, T, d), dtype=torch.float64).uniform_(-6.0, 6.0, generator=gen)
    lam = torch.exp(log_lam)  # (3, T, d)

    covs = [[torch.diag(lam[k, t]) for t in range(T)] for k in range(3)]
    log_det = log_lam.sum(dim=-1)  # (3, T)
    # ratio[k, l, t, j] = lam[k, t, j] / lam[l, t, j]
    ratio = lam[:, None, :, :] / lam[None, :, :, :]  # (3, 3, T, d)

    rows: list[dict] = []
    for N in budgets:
        allocs = _allocations(T, N)
        # Common random numbers: one fixed standard-normal tensor per (family, k, N)
        # Shape (3, R, T, N, d), cumulative sum of squares along N axis -> (3, R, T, N+1, d)
        z_sq_cum = torch.zeros((3, R, T, N + 1, d), dtype=torch.float64)
        for k in range(3):
            z = torch.randn((R, T, N, d), generator=gen, dtype=torch.float64)
            z_sq_cum[k, :, :, 1:, :] = torch.cumsum(z * z, dim=2)

        # Precompute log P_l(D_r) for each true k, allocation a, candidate l -> (A, 3, 3, R)
        # Constant -0.5 * N * d * log(2*pi) cancels in log P_k - logsumexp_l(log pi_l + log P_l).
        A = len(allocs)
        log_p = torch.empty((A, 3, 3, R), dtype=torch.float64)
        for a_idx, n_vec in enumerate(allocs):
            n_t = torch.tensor(n_vec, dtype=torch.float64)  # (T,)
            # sum_t n_t * log_det[l, t] -> (3,)
            ld_term = (log_det * n_t[None, :]).sum(dim=-1)  # (3,)
            # Gather z_sq_cum for each t at index n_vec[t]: (3, R, T, d)
            s_k = torch.stack([z_sq_cum[:, :, t, n_vec[t], :] for t in range(T)], dim=2)
            # quad[k, l, r] = sum_{t,j} s_k[k, r, t, j] * ratio[k, l, t, j]
            quad = torch.einsum("krtj,kltj->klr", s_k, ratio)
            log_p[a_idx] = -0.5 * (ld_term[None, :, None] + quad)

        for p in priors:
            prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64)
            log_pi = torch.log(prior)

            # Evaluate Î(n) and per-draw v_{k,r}(n) for every allocation
            i_hat = torch.empty(A, dtype=torch.float64)
            se_i = torch.empty(A, dtype=torch.float64)
            v_all = torch.empty((A, 3, R), dtype=torch.float64)
            for a_idx in range(A):
                lp = log_p[a_idx]  # (3, 3, R): [true k, cand l, r]
                # log_p_true[k, r] = lp[k, k, r]
                lp_true = lp.diagonal(dim1=0, dim2=1).T  # (3, R)
                lse = torch.logsumexp(lp + log_pi[None, :, None], dim=1)  # (3, R)
                v = lp_true - lse  # (3, R)
                v_all[a_idx] = v
                means_k = v.mean(dim=-1)  # (3,)
                vars_k = v.var(dim=-1, unbiased=True)  # (3,)
                i_hat[a_idx] = (prior * means_k).sum()
                se_i[a_idx] = torch.sqrt(((prior * prior) * vars_k).sum() / R)

            best_mc_idx = int(torch.argmax(i_hat).item())

            # Evaluate graph_information_bounds for every allocation; ties -> first
            lowers = []
            bounds_list = []
            for n_vec in allocs:
                b = graph_information_bounds(covs, prior, torch.tensor(n_vec, dtype=torch.float64))
                lowers.append(float(b["lower"].item()))
                bounds_list.append(b)
            best_l_idx = max(range(A), key=lambda idx: lowers[idx])
            b_L = bounds_list[best_l_idx]

            i_L = float(i_hat[best_l_idx].item())
            se_L = float(se_i[best_l_idx].item())
            i_star = float(i_hat[best_mc_idx].item())
            r_hat = i_L / i_star if i_star > 0.0 else 1.0

            # Paired delta-method SE for r_hat = Î(n_L) / Î(n̂*)
            if best_l_idx == best_mc_idx or i_star <= 0.0:
                se_r = 0.0
            else:
                diff = v_all[best_l_idx] - r_hat * v_all[best_mc_idx]  # (3, R)
                vars_diff = diff.var(dim=-1, unbiased=True)
                se_r = float(torch.sqrt(((prior * prior) * vars_diff).sum() / R).item()) / i_star

            rows.append(
                {
                    "family": fam_idx,
                    "T": T,
                    "d": d,
                    "p": p,
                    "N": N,
                    "n_L": list(allocs[best_l_idx]),
                    "n_star": list(allocs[best_mc_idx]),
                    "i_L": i_L,
                    "se_L": se_L,
                    "i_star": i_star,
                    "r_hat": r_hat,
                    "se_r": se_r,
                    "lower": float(b_L["lower"].item()),
                    "upper": float(b_L["upper"].item()),
                    "ratio_certificate": float(b_L["ratio_certificate"].item()),
                    "guarantee": float(b_L["guarantee"].item()),
                    "lam": lam[1:].tolist(),
                }
            )
    return rows


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    priors = [1e-4, 1e-3, 1e-2, 0.1, 1.0 / 3.0]
    budgets = [1, 2, 4]
    R = 20_000
    configs = [(2, 1), (2, 2), (3, 1), (3, 2)]
    n_families = 40

    # 1-family pilot to check projected runtime
    t_p0 = time.perf_counter()
    first_rows = _eval_family(0, configs[0][0], configs[0][1], priors, budgets, R)
    pilot_s = time.perf_counter() - t_p0
    if pilot_s * n_families > 25.0 * 60.0:
        n_families = 25

    all_rows = list(first_rows)
    for fam_idx in range(1, n_families):
        T, d = configs[fam_idx % len(configs)]
        all_rows.extend(_eval_family(fam_idx, T, d, priors, budgets, R))

    wall_s = time.perf_counter() - t0

    # Aggregate per p
    per_p = []
    for p in priors:
        sub = [r for r in all_rows if r["p"] == p]
        r_vals = torch.tensor([r["r_hat"] for r in sub], dtype=torch.float64)
        worst = min(sub, key=lambda r: r["r_hat"])
        cert_ratios = torch.tensor(
            [r["ratio_certificate"] / r["r_hat"] if r["r_hat"] > 0 else 1.0 for r in sub],
            dtype=torch.float64,
        )
        per_p.append(
            {
                "p": p,
                "cells": len(sub),
                "min_r": worst["r_hat"],
                "min_r_se": worst["se_r"],
                "q01_r": float(torch.quantile(r_vals, 0.01).item()),
                "median_r": float(torch.median(r_vals).item()),
                "frac_lt_099": sum(1 for r in sub if r["r_hat"] < 0.99) / len(sub),
                "median_cert_over_r": float(torch.median(cert_ratios).item()),
                "guarantee": sub[0]["guarantee"],
            }
        )

    worst_cell = min(all_rows, key=lambda r: r["r_hat"])

    # Predictions
    p1_hit = all(r["r_hat"] >= r["guarantee"] - 3.0 * r["se_r"] for r in all_rows)
    p2_hit = all(r["ratio_certificate"] <= r["r_hat"] + 3.0 * r["se_r"] for r in all_rows)
    p3_hit = all(
        (r["lower"] - 3.0 * r["se_L"] <= r["i_L"] <= r["upper"] + 3.0 * r["se_L"])
        for r in all_rows
    )
    p4_min = min(r["r_hat"] for r in all_rows if abs(r["p"] - 1.0 / 3.0) < 1e-12)
    p4_hit = p4_min >= 0.9
    p5_min = min(r["r_hat"] for r in all_rows if r["p"] <= 1e-3 + 1e-12)
    p5_hit = p5_min < 0.5

    predictions = {
        "P1": "HIT" if p1_hit else "MISS",
        "P2": "HIT" if p2_hit else "MISS",
        "P3": "HIT" if p3_hit else "MISS",
        "P4": "HIT" if p4_hit else "MISS",
        "P5": "HIT" if p5_hit else "MISS",
    }

    lib_path = Path(sys.modules["torchoed"].__file__).resolve().parents[2]
    lib_sha = os.environ.get("TORCHOED_LIB_SHA", _git_sha(lib_path))

    out = {
        "meta": {
            "cpu": platform.processor() or platform.machine(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "library_sha": lib_sha,
            "families": n_families,
            "R": R,
            "wall_seconds": round(wall_s, 3),
        },
        "per_p": per_p,
        "worst_cell": worst_cell,
        "predictions": predictions,
        "cells": [
            {k: v for k, v in r.items() if k != "lam"}
            for r in all_rows
        ],
    }

    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Write summary.md
    lines = [
        "# Phase S RQ2 / P16: K = 3 Skewed-Prior Regret Sweep (#2102)",
        "",
        f"- **CPU:** {out['meta']['cpu']} (1 thread)",
        f"- **OS:** {out['meta']['os']}",
        f"- **Python / PyTorch:** {out['meta']['python']} / {out['meta']['torch']}",
        f"- **Library SHA (PR #2080 head):** `{lib_sha}`",
        f"- **Families:** {n_families} · **R:** {R} · **Wall time:** {wall_s:.2f} s",
        "",
        "## Regret and §296 Certificates by Prior `p` (prior = `(1 - 2p, p, p)`)",
        "",
        "| `p` | Cells | min `r̂` ± SE | 1% q | median `r̂` | frac `r̂ < 0.99` | median `cert / r̂` | `guarantee` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_p:
        p_str = "1/3" if abs(row["p"] - 1.0 / 3.0) < 1e-12 else f"{row['p']:g}"
        lines.append(
            f"| {p_str} | {row['cells']} | {row['min_r']:.6f} ± {row['min_r_se']:.6f} | "
            f"{row['q01_r']:.6f} | {row['median_r']:.6f} | {row['frac_lt_099']:.4f} | "
            f"{row['median_cert_over_r']:.4f} | {row['guarantee']:.6f} |"
        )

    wc = worst_cell
    p_wc = "1/3" if abs(wc["p"] - 1.0 / 3.0) < 1e-12 else f"{wc['p']:g}"
    lines.extend(
        [
            "",
            "## Worst Cell",
            "",
            f"- **Family:** {wc['family']} (`T={wc['T']}`, `d={wc['d']}`), `N={wc['N']}`, `p={p_wc}`",
            f"- **Allocations:** `n_L = {wc['n_L']}`, `n̂* = {wc['n_star']}`",
            f"- **Regret ratio:** `r̂ = {wc['r_hat']:.6f} ± {wc['se_r']:.6f}` (`ratio_certificate = {wc['ratio_certificate']:.6f}`, `guarantee = {wc['guarantee']:.6f}`)",
            f"- **Diagonal `λ` (candidates 1, 2):** `{wc['lam']}`",
            "",
            "## Predictions",
            "",
            f"- **P1** (§296 (b), `r̂ ≥ guarantee - 3 SE` everywhere): **{predictions['P1']}**",
            f"- **P2** (§296 (c), `ratio_certificate ≤ r̂ + 3 SE` everywhere): **{predictions['P2']}**",
            f"- **P3** (§267 (a)/§296 (a), `lower - 3 SE ≤ Î(n_L) ≤ upper + 3 SE` everywhere): **{predictions['P3']}**",
            f"- **P4** (`min r̂ ≥ 0.9` at `p = 1/3`; observed `{p4_min:.6f}`): **{predictions['P4']}**",
            f"- **P5** (`min r̂ < 0.5` at `p ≤ 1e-3`; observed `{p5_min:.6f}`): **{predictions['P5']}**",
            "",
            "## Summary",
            "",
            (
                f"Across all {len(all_rows)} K = 3 cells, the proved §296/§267 bounds P1–P3 are "
                f"{predictions['P1']}/{predictions['P2']}/{predictions['P3']}. "
                f"At uniform prior p = 1/3, min r̂ = {p4_min:.4f} (P4: {predictions['P4']}), "
                f"whereas under skewed priors p ≤ 1e-3, min r̂ drops to {p5_min:.4f} (P5: {predictions['P5']}). "
                f"The worst cell occurs at family {wc['family']} (T={wc['T']}, d={wc['d']}, N={wc['N']}, p={p_wc}) "
                f"with r̂ = {wc['r_hat']:.4f} ± {wc['se_r']:.4f}."
            ),
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Done in {wall_s:.2f}s | Predictions: {predictions}")


if __name__ == "__main__":
    main()
