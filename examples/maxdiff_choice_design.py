"""MaxDiff (best-worst) and MNL D-optimal choice designs (docs/P4_GATE.md §167, §171)."""

import torch

from torchoed import choice_design, choice_error


def main():
    levels = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    candidates = torch.cartesian_prod(levels, levels)
    beta = torch.tensor([0.5, -0.5], dtype=torch.float64)
    results = {}
    for model in ("mnl", "sequential", "paired"):
        result = choice_design(candidates, 4, 3, beta, "D", model=model, generator=torch.Generator().manual_seed(0))
        results[model] = result
        print(f"{model}: D-error {result['error']:.12f}, passes {result['iterations']}, converged {result['converged']}")
        for s, choice_set in enumerate(result["X"].tolist()):
            print(f"  set {s + 1}: {choice_set}")
    mnl_seq_err = choice_error(results["mnl"]["X"], beta, "D", model="sequential")
    results["mnl_design_sequential_error"] = mnl_seq_err
    print(f"mnl design under sequential model: D-error {mnl_seq_err:.12f}")
    return results


if __name__ == "__main__":
    main()
