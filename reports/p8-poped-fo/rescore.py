"""Rescore PopED FO FIM outputs against torchoed.operators.population.population_fim (#1445)."""

import json
from pathlib import Path

import torch

from torchoed.operators.population import population_fim


def onecomp_model(times: torch.Tensor, beta: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cl = beta[0] * torch.exp(b[0])
    v = beta[1] * torch.exp(b[1])
    return (1.0 / v) * torch.exp(-(cl / v) * times)


def main() -> None:
    here = Path(__file__).resolve().parent
    data = json.loads((here / "results.json").read_text(encoding="utf-8"))
    beta = torch.tensor([1.0, 1.0], dtype=torch.float64)
    omega2 = torch.tensor([0.1, 0.1], dtype=torch.float64)

    t1 = torch.tensor([0.5, 2.0], dtype=torch.float64)
    ref = {
        "case1": {
            "reduced": population_fim(onecomp_model, t1, beta, omega2, sigma_add2=0.01, residual="additive", reduced=True),
            "full": population_fim(onecomp_model, t1, beta, omega2, sigma_add2=0.01, residual="additive", reduced=False),
        },
        "case2": {
            "reduced": sum(
                population_fim(onecomp_model, torch.tensor([t], dtype=torch.float64), beta, omega2, sigma_add2=0.01, residual="additive", reduced=True)
                for t in (0.25, 1.0, 2.0)
            ),
            "full": sum(
                population_fim(onecomp_model, torch.tensor([t], dtype=torch.float64), beta, omega2, sigma_add2=0.01, residual="additive", reduced=False)
                for t in (0.25, 1.0, 2.0)
            ),
        },
    }

    print(f"PopED {data['poped_version']} / {data['r_version']} / torch {torch.__version__}")
    print("Parameter order (both PopED and TorchOED): (CL, V, omega2_CL, omega2_V, sigma_add2)")
    for case in ("case1", "case2"):
        print(f"\n=== {case} ===")
        for k_str, entry in data[case].items():
            if not entry.get("ok"):
                print(f"  fim.calc.type={k_str}: ERROR ({entry.get('error')})")
                continue
            pmat = torch.tensor(entry["matrix"], dtype=torch.float64)
            for form in ("reduced", "full"):
                tmat = ref[case][form].detach()
                rel = float((pmat - tmat).abs().max() / tmat.abs().max())
                verdict = "MATCH" if rel <= 1e-8 else "DIFF"
                print(f"  fim.calc.type={k_str} vs TorchOED {form:7s}: max|dI|/max|I| = {rel:.3e}  [{verdict}]")


if __name__ == "__main__":
    main()
