"""Phase S RQ2 / P16 / W26 G3: K=3 regret map — §305 global_ratio vs §296 certificate (#2148)."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import torch

from torchoed.causal import graph_information_bounds

ROOT = Path(__file__).resolve().parents[2]
SRC_RESULTS = ROOT / "reports" / "s-rq2-k3" / "results.json"
OUT_DIR = Path(__file__).resolve().parent


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _build_family_covs(fam_idx: int, T: int, d: int) -> tuple[list[list[torch.Tensor]], torch.Tensor]:
    # Verbatim family generator from reports/s-rq2-k3/run.py (commit 7a3b587e).
    gen = torch.Generator().manual_seed(5000 + fam_idx)
    log_lam = torch.zeros((3, T, d), dtype=torch.float64)
    log_lam[1:] = torch.empty((2, T, d), dtype=torch.float64).uniform_(-6.0, 6.0, generator=gen)
    lam = torch.exp(log_lam)
    covs = [[torch.diag(lam[k, t]) for t in range(T)] for k in range(3)]
    return covs, lam


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    src = json.loads(SRC_RESULTS.read_text(encoding="utf-8"))
    src_rows = src["cells"]

    cov_cache: dict[tuple[int, int, int], list[list[torch.Tensor]]] = {}
    rows: list[dict] = []
    for r in src_rows:
        key = (int(r["family"]), int(r["T"]), int(r["d"]))
        if key not in cov_cache:
            covs, lam = _build_family_covs(*key)
            cov_cache[key] = covs
        covs = cov_cache[key]
        p = float(r["p"])
        prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64)
        n_L = torch.tensor(r["n_L"], dtype=torch.float64)
        b = graph_information_bounds(covs, prior, n_L)
        ratio_cert = float(b["ratio_certificate"].item())
        global_upper = float(b["global_upper"].item())
        global_ratio = float(b["global_ratio"].item())
        upper = float(b["upper"].item())
        r_hat = float(r["r_hat"])
        se_r = float(r["se_r"])
        rows.append(
            {
                "family": int(r["family"]),
                "T": int(r["T"]),
                "d": int(r["d"]),
                "p": p,
                "N": int(r["N"]),
                "n_L": r["n_L"],
                "r_hat": r_hat,
                "se_r": se_r,
                "ratio_certificate": ratio_cert,
                "global_upper": global_upper,
                "global_ratio": global_ratio,
                "upper": upper,
                "gain": global_ratio - ratio_cert,
                "cert_over_r": ratio_cert / r_hat if r_hat > 0.0 else 1.0,
                "global_over_r": global_ratio / r_hat if r_hat > 0.0 else 1.0,
            }
        )

    wall_s = time.perf_counter() - t0
    priors = [1e-4, 1e-3, 1e-2, 0.1, 1.0 / 3.0]
    per_p = []
    for p in priors:
        sub = [x for x in rows if abs(x["p"] - p) < 1e-12]
        c_ratios = torch.tensor([x["cert_over_r"] for x in sub], dtype=torch.float64)
        g_ratios = torch.tensor([x["global_over_r"] for x in sub], dtype=torch.float64)
        worst_c = min(sub, key=lambda x: x["cert_over_r"])
        worst_g = min(sub, key=lambda x: x["global_over_r"])
        per_p.append(
            {
                "p": p,
                "cells": len(sub),
                "median_cert_over_r": float(torch.median(c_ratios).item()),
                "min_cert_over_r": worst_c["cert_over_r"],
                "worst_cert_cell": {k: worst_c[k] for k in ("family", "T", "d", "N", "r_hat", "ratio_certificate", "cert_over_r")},
                "median_global_over_r": float(torch.median(g_ratios).item()),
                "min_global_over_r": worst_g["global_over_r"],
                "worst_global_cell": {k: worst_g[k] for k in ("family", "T", "d", "N", "r_hat", "global_ratio", "global_over_r")},
                "gain_ge_005": sum(1 for x in sub if x["gain"] >= 0.05),
                "max_gain": max(x["gain"] for x in sub),
            }
        )

    p1 = all(x["global_ratio"] >= x["ratio_certificate"] - 1e-12 for x in rows)
    p2 = all(x["global_ratio"] <= x["r_hat"] + 3.0 * x["se_r"] for x in rows)
    p3_val = per_p[0]["median_global_over_r"]
    p3 = p3_val >= 0.35
    p4_cnt = sum(1 for x in rows if x["gain"] >= 0.05)
    p4 = p4_cnt >= 1

    meta = {
        "cpu": platform.processor(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "library_sha": _git_sha(ROOT),
        "source_results": "reports/s-rq2-k3/results.json",
        "cells": len(rows),
        "wall_s": wall_s,
    }
    predictions = {
        "P1": {"hit": p1, "min_diff": min(x["global_ratio"] - x["ratio_certificate"] for x in rows)},
        "P2": {"hit": p2, "max_excess": max(x["global_ratio"] - (x["r_hat"] + 3.0 * x["se_r"]) for x in rows)},
        "P3": {"hit": p3, "median_global_over_r_at_1e4": p3_val},
        "P4": {"hit": p4, "cells_gain_ge_005": p4_cnt, "max_gain": max(x["gain"] for x in rows)},
    }
    out = {"meta": meta, "predictions": predictions, "per_p": per_p, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"meta": meta, "predictions": predictions, "per_p": per_p}, indent=2))


if __name__ == "__main__":
    main()
