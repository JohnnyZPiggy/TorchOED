"""Local and Bayesian D-optimal choice designs by single-row exchange (P4_GATE §167)."""
import torch

from torchoed import choice_design


def main():
    candidates = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
    beta = torch.tensor([0.5, -0.5], dtype=torch.float64)
    draws = beta + 0.25 * torch.randn(20, 2, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    results = {}
    for name, b in (("local D", beta), ("Bayesian D", draws)):
        result = choice_design(candidates, 2, 2, b, "D", generator=torch.Generator().manual_seed(0))
        results[name] = result
        print(f"{name}: D-error {result['error']:.12f}, passes {result['iterations']}, converged {result['converged']}")
        for s, choice_set in enumerate(result["X"].tolist()):
            print(f"  set {s + 1}: {choice_set}")
    return results


if __name__ == "__main__":
    main()
