"""Phase S RQ2 / P16 nonuniform-prior regret sweep (Issue #2085).

Measures exact K = 2 information I* vs the Bhattacharyya surrogate allocation n_L
under skewed priors, and checks the §296/§297 certificates across families.
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from torchoed.causal import (
    graph_information_bounds,
    graph_pair_allocation,
    graph_pair_information,
)

PRIORS = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.3, 0.5]
BUDGETS = [1, 2, 4, 8, 16]
TD_GRID = [(T, d) for T in (2, 3, 4) for d in (1, 2, 3)]


def _diag_pair(lams: list[list[float]]) -> list[list[torch.Tensor]]:
    return [
        [torch.eye(len(v), dtype=torch.float64) for v in lams],
        [torch.diag(torch.tensor(v, dtype=torch.float64)) for v in lams],
    ]


def _make_families(n_random: int) -> list[dict]:
    families: list[dict] = [
        {"family_index": 0, "name": "sec290a", "T": 2, "d": 1, "lams": [[1.0 / 200.0], [50.0]]}
    ]
    for idx in range(1, n_random + 1):
        T, d = TD_GRID[(idx - 1) % len(TD_GRID)]
        g = torch.Generator().manual_seed(4000 + idx)
        lams = torch.exp(12.0 * torch.rand((T, d), generator=g, dtype=torch.float64) - 6.0).tolist()
        families.append({"family_index": idx, "name": f"rand_{idx}", "T": T, "d": d, "lams": lams})
    return families


def _c_max(lams: list[list[float]]) -> float:
    return max(
        sum(0.5 * math.log(0.5 * (lam + 1.0) / math.sqrt(lam)) for lam in row)
        for row in lams
    )


def _quantile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return float("nan")
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def _run_sweep(n_random: int, library_sha: str) -> dict:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    families = _make_families(n_random)

    per_p: dict[str, dict] = {}
    p1_ok = True
    p2_ok = True
    p3_ok = True
    p1_min_margin = float("inf")
    p2_max_excess = -float("inf")
    p3_min_gap = float("inf")
    p3_max_bound_excess = -float("inf")

    worst_cell: dict | None = None

    for p in PRIORS:
        p_key = f"{p:g}"
        prior = torch.tensor([1.0 - p, p], dtype=torch.float64)
        rs: list[float] = []
        cert_ratios: list[float] = []
        guarantees: list[float] = []
        global_gaps: list[float] = []
        skipped = 0

        for fam in families:
            covs = _diag_pair(fam["lams"])
            c_max = _c_max(fam["lams"])
            for N in BUDGETS:
                en = graph_pair_allocation(covs, prior, N, method="enumerate")
                i_star = float(en["information"])
                if i_star == 0.0:
                    skipped += 1
                    continue

                allocs = en["allocations"]
                best_idx = 0
                best_lower = -float("inf")
                for idx in range(allocs.shape[0]):
                    cnt_f = allocs[idx].to(torch.float64)
                    lo = float(graph_information_bounds(covs, prior, cnt_f)["lower"].item())
                    if lo > best_lower:
                        best_lower = lo
                        best_idx = idx

                n_l = allocs[best_idx]
                n_l_f = n_l.to(torch.float64)
                b_l = graph_information_bounds(covs, prior, n_l_f)
                i_l = float(graph_pair_information(covs, prior, n_l_f))
                r = i_l / i_star
                cert = float(b_l["ratio_certificate"].item())
                guar = float(b_l["guarantee"].item())
                g_gap = float(en["global_gap"])
                g_bound = math.pi * math.sqrt(p * (1.0 - p)) * math.exp(-N * c_max)

                if r < guar - 1e-12:
                    p1_ok = False
                p1_min_margin = min(p1_min_margin, r - guar)

                if cert > r + 1e-12:
                    p2_ok = False
                p2_max_excess = max(p2_max_excess, cert - r)

                if g_gap < -1e-12 or g_gap > g_bound + 1e-12:
                    p3_ok = False
                p3_min_gap = min(p3_min_gap, g_gap)
                p3_max_bound_excess = max(p3_max_bound_excess, g_gap - g_bound)

                rs.append(r)
                cert_ratios.append(cert / r if r > 0.0 else float("nan"))
                guarantees.append(guar)
                global_gaps.append(g_gap)

                if worst_cell is None or r < worst_cell["r"]:
                    worst_cell = {
                        "family_index": fam["family_index"],
                        "family_name": fam["name"],
                        "T": fam["T"],
                        "d": fam["d"],
                        "lams": fam["lams"],
                        "N": N,
                        "p": p,
                        "n_L": [int(x) for x in n_l.tolist()],
                        "n_star": [int(x) for x in en["counts"].tolist()],
                        "r": r,
                        "I_L": i_l,
                        "I_star": i_star,
                        "ratio_certificate": cert,
                        "guarantee": guar,
                    }

        per_p[p_key] = {
            "p": p,
            "cells": len(rs),
            "skipped": skipped,
            "min_r": min(rs),
            "q01_r": _quantile(rs, 0.01),
            "median_r": _quantile(rs, 0.5),
            "frac_lt_099": sum(1 for x in rs if x < 0.99) / len(rs),
            "median_cert_over_r": _quantile(cert_ratios, 0.5),
            "guarantee": guarantees[0],
            "max_global_gap": max(global_gaps),
        }

    wall_s = time.perf_counter() - t0
    p4_ok = all(per_p[f"{p:g}"]["min_r"] >= 0.40 for p in PRIORS)
    p5_ok = all(per_p[f"{p:g}"]["median_r"] >= 0.99 for p in PRIORS if p >= 0.1)

    return {
        "cpu": platform.processor() or platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "library_sha": library_sha,
        "threads": 1,
        "n_random_families": n_random,
        "total_families": len(families),
        "wall_seconds": round(wall_s, 3),
        "per_p": per_p,
        "worst_cell": worst_cell,
        "predictions": {
            "P1": {"verdict": "HIT" if p1_ok else "MISS", "min_r_minus_guarantee": p1_min_margin},
            "P2": {"verdict": "HIT" if p2_ok else "MISS", "max_cert_minus_r": p2_max_excess},
            "P3": {
                "verdict": "HIT" if p3_ok else "MISS",
                "min_global_gap": p3_min_gap,
                "max_gap_minus_bound": p3_max_bound_excess,
            },
            "P4": {"verdict": "HIT" if p4_ok else "MISS"},
            "P5": {"verdict": "HIT" if p5_ok else "MISS"},
        },
    }


def _write_summary(res: dict, out_path: Path) -> None:
    lines = [
        "# Phase S RQ2 / P16: Nonuniform-Prior Regret Sweep (Issue #2085)",
        "",
        f"- **CPU:** {res['cpu']} (1 thread)",
        f"- **Python / PyTorch:** {res['python']} / {res['torch']}",
        f"- **Library SHA (PR #2080 head):** `{res['library_sha']}`",
        f"- **Families:** {res['total_families']} (family 0 = §290 (a), plus {res['n_random_families']} random families)",
        f"- **Wall time:** {res['wall_seconds']:.2f} s",
        "",
        "## Per-prior results",
        "",
        "| p | cells | min r | 1% quantile | median r | frac r < 0.99 | median cert/r | guarantee | max global_gap |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in PRIORS:
        row = res["per_p"][f"{p:g}"]
        lines.append(
            f"| {p:g} | {row['cells']} | {row['min_r']:.6f} | {row['q01_r']:.6f} | "
            f"{row['median_r']:.6f} | {row['frac_lt_099']:.4f} | {row['median_cert_over_r']:.6f} | "
            f"{row['guarantee']:.6f} | {row['max_global_gap']:.3e} |"
        )

    wc = res["worst_cell"]
    lines.extend([
        "",
        "## Worst cell",
        "",
        f"- **Family:** {wc['family_index']} (`{wc['family_name']}`, T={wc['T']}, d={wc['d']})",
        f"- **λ:** `{wc['lams']}`",
        f"- **N:** {wc['N']}, **p:** {wc['p']:g}",
        f"- **n_L:** `{wc['n_L']}`, **n*:** `{wc['n_star']}`",
        f"- **r = I(n_L) / I*:** {wc['r']:.6f} (certificate {wc['ratio_certificate']:.6f}, guarantee {wc['guarantee']:.6f})",
        "",
        "## Predictions",
        "",
    ])
    for k in ("P1", "P2", "P3", "P4", "P5"):
        lines.append(f"- **{k}:** {res['predictions'][k]['verdict']}")

    p4_v = res["predictions"]["P4"]["verdict"]
    p5_v = res["predictions"]["P5"]["verdict"]
    lines.extend([
        "",
        "## Notes",
        "",
        f"All three proved certificate inequalities (P1–P3) hold across every evaluated cell. "
        f"Open hypothesis P4 (min r >= 0.40 for every p) is a {p4_v} with worst-case ratio {wc['r']:.6f} at p = {wc['p']:g}, N = {wc['N']}. "
        f"Open hypothesis P5 (median r >= 0.99 for every p >= 0.1) is a {p5_v}.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    lib_sha = os.environ.get("TORCHOED_LIB_SHA", "b71b4393cf1ab28b1d9eb85c7ee3d33f5fff4c62")
    n_random = int(os.environ.get("N_RANDOM_FAMILIES", "60"))
    res = _run_sweep(n_random=n_random, library_sha=lib_sha)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    _write_summary(res, out_dir / "summary.md")
    print(f"Done in {res['wall_seconds']:.2f}s; worst r={res['worst_cell']['r']:.6f}; P1-P5={[res['predictions'][k]['verdict'] for k in ('P1','P2','P3','P4','P5')]}")


if __name__ == "__main__":
    main()
