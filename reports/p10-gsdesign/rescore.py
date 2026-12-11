"""CPU re-scoring of R gsDesign oracle outputs with TorchOED group_sequential_* (#1480)."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import torch

from torchoed.group_sequential import (
    group_sequential_bounds,
    group_sequential_inflation,
    group_sequential_power,
)

SFU_MAP = {
    "sfLDOF": ("OF", None),
    "sfLDPocock": ("P", None),
    "sfHSD": ("HSD", "sfupar"),
}


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    oracle = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))

    rows = []
    for c in oracle["cases"]:
        t = torch.tensor(c["timing"], dtype=torch.float64)
        spending, gamma_key = SFU_MAP[c["sfu"]]
        gamma = float(c[gamma_key]) if gamma_key is not None else None
        alpha = float(c["alpha"])
        power_target = 1.0 - float(c["beta"])

        res_b = group_sequential_bounds(t, alpha=alpha, spending=spending, gamma=gamma)
        bounds = res_b["bounds"]
        cum_alpha = res_b["cumulative_alpha"]
        infl = group_sequential_inflation(bounds, t, alpha=alpha, power=power_target)
        h0_pwr = group_sequential_power(bounds, t, 0.0)

        r_bounds = torch.tensor(c["upper_bounds"], dtype=torch.float64)
        r_cum = torch.tensor(c["cum_alpha_h0"], dtype=torch.float64)
        max_db = float((bounds - r_bounds).abs().max().item())
        d_infl = abs(infl - float(c["inflation"]))
        max_da = float((cum_alpha - r_cum).abs().max().item())
        match = max_db <= 1e-6 and d_infl <= 1e-6

        rows.append(
            {
                "id": c["id"],
                "k": c["k"],
                "sfu": c["sfu"],
                "sfupar": c["sfupar"],
                "timing": c["timing"],
                "torchoed_bounds": [float(x) for x in bounds.tolist()],
                "r_bounds": c["upper_bounds"],
                "max_abs_delta_bound": max_db,
                "torchoed_inflation": infl,
                "r_inflation": float(c["inflation"]),
                "abs_delta_inflation": d_infl,
                "torchoed_cum_alpha_h0": [float(x) for x in cum_alpha.tolist()],
                "r_cum_alpha_h0": c["cum_alpha_h0"],
                "max_abs_delta_cum_alpha_h0": max_da,
                "h0_power_check": float(h0_pwr["power"]),
                "verdict": "MATCH" if match else "MISMATCH",
            }
        )

    oracle["torchoed_rescore"] = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cpu_model": platform.processor(),
        "conventions": {
            "sfLDOF": "2 * (1 - Phi(z_{1-alpha/2} / sqrt(t)))",
            "sfLDPocock": "alpha * log(1 + (e - 1) * t)",
            "sfHSD": "alpha * (1 - exp(-gamma * t)) / (1 - exp(-gamma)), same gamma sign as gsDesign sfupar",
        },
        "cases": rows,
    }
    (out_dir / "results.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(
            f"Case ({r['id']}): max|d_bound|={r['max_abs_delta_bound']:.3e}, "
            f"|d_infl|={r['abs_delta_inflation']:.3e}, max|d_alpha|={r['max_abs_delta_cum_alpha_h0']:.3e} -> {r['verdict']}"
        )


if __name__ == "__main__":
    main()
