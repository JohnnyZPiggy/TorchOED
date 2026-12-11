"""CPU re-scoring of R pwr oracle outputs with TorchOED power_* (#1504)."""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import torch

from torchoed.power import cohen_h, power_means, power_proportions


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    oracle = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in oracle["cases"]}

    checks = []

    # 1. pwr.t.test(n = 20, d = 0.75)
    c = by_id["t_two_power"]
    r = power_means(d=0.75, n=20, alpha=0.05, kind="two-sample")
    dp = abs(r["power"] - float(c["power"]))
    checks.append({
        "id": c["id"], "call": "power_means(d=0.75, n=20, kind='two-sample')",
        "r_val": float(c["power"]), "torchoed_val": r["power"], "delta": dp,
        "metric": "|Δ power|", "verdict": "MATCH" if dp <= 1e-8 else "MISMATCH",
    })

    # 2. pwr.t.test(d = 0.3, power = 0.8)
    c = by_id["t_two_n"]
    r = power_means(d=0.3, power=0.8, alpha=0.05, kind="two-sample")
    n_ceil = math.ceil(float(c["n"]))
    checks.append({
        "id": c["id"], "call": "power_means(d=0.3, power=0.8, kind='two-sample')",
        "r_val": float(c["n"]), "r_ceil": n_ceil, "torchoed_val": r["n"], "delta": r["n"] - n_ceil,
        "metric": "n == ceil(n_pwr)", "verdict": "MATCH" if r["n"] == n_ceil else "MISMATCH",
    })

    # 3. pwr.t.test(d = 0.5, power = 0.9, type = "paired")
    c = by_id["t_paired_n"]
    r = power_means(d=0.5, power=0.9, alpha=0.05, kind="paired")
    n_ceil = math.ceil(float(c["n"]))
    checks.append({
        "id": c["id"], "call": "power_means(d=0.5, power=0.9, kind='paired')",
        "r_val": float(c["n"]), "r_ceil": n_ceil, "torchoed_val": r["n"], "delta": r["n"] - n_ceil,
        "metric": "n == ceil(n_pwr)", "verdict": "MATCH" if r["n"] == n_ceil else "MISMATCH",
    })

    # 4. pwr.2p.test(h = 0.3, n = 80)
    c = by_id["p2_power"]
    r = power_proportions(h=0.3, n=80, alpha=0.05, kind="two-sample")
    dp = abs(r["power"] - float(c["power"]))
    checks.append({
        "id": c["id"], "call": "power_proportions(h=0.3, n=80, kind='two-sample')",
        "r_val": float(c["power"]), "torchoed_val": r["power"], "delta": dp,
        "metric": "|Δ power|", "verdict": "MATCH" if dp <= 1e-8 else "MISMATCH",
    })

    # 5. pwr.2p.test(h = ES.h(0.65, 0.45), power = 0.9)
    c = by_id["p2_es_h_n"]
    h_val = cohen_h(0.65, 0.45)
    dh = abs(h_val - float(c["h"]))
    r = power_proportions(h=h_val, power=0.9, alpha=0.05, kind="two-sample")
    rel_dn = abs(r["n"] - float(c["n"])) / float(c["n"])
    checks.append({
        "id": c["id"], "call": "power_proportions(h=cohen_h(0.65, 0.45), power=0.9, kind='two-sample')",
        "r_val": float(c["n"]), "torchoed_val": r["n"], "delta": rel_dn, "delta_h": dh,
        "metric": "rel |Δ n|", "verdict": "MATCH" if rel_dn <= 1e-6 else "MISMATCH",
    })

    # 6. pwr.p.test(h = 0.2, power = 0.8)
    c = by_id["p1_n"]
    r = power_proportions(h=0.2, power=0.8, alpha=0.05, kind="one-sample")
    rel_dn = abs(r["n"] - float(c["n"])) / float(c["n"])
    checks.append({
        "id": c["id"], "call": "power_proportions(h=0.2, power=0.8, kind='one-sample')",
        "r_val": float(c["n"]), "torchoed_val": r["n"], "delta": rel_dn,
        "metric": "rel |Δ n|", "verdict": "MATCH" if rel_dn <= 1e-6 else "MISMATCH",
    })

    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, CPU {platform.processor()}")
    for row in checks:
        extra = f", |Δ h|={row['delta_h']:.3e}" if "delta_h" in row else ""
        print(f"{row['id']}: R={row['r_val']:.12g}, TorchOED={row['torchoed_val']}, {row['metric']}={row['delta']:.3e}{extra} -> {row['verdict']}")


if __name__ == "__main__":
    main()
