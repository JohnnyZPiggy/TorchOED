"""Away-step Frank–Wolfe approximate D/A designs for a quadratic on [-1, 1] (docs/P5_GATE.md §172)."""
import torch

from torchoed import approximate_design


def main():
    x = torch.linspace(-1, 1, 101, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), 1)
    w0 = torch.full((101,), 1 / 101, dtype=torch.float64)
    out = {}
    for criterion in ("D", "A"):
        away = approximate_design(F, criterion, tol=1e-10, initial_weights=w0, method="away")
        pair = approximate_design(F, criterion, tol=1e-10, initial_weights=w0)
        support = away["weights"].nonzero().flatten().tolist()
        weights = away["weights"][support].tolist()
        entry = dict(
            support=support,
            weights=weights,
            value=float(away["value"]),
            bound=float(away["efficiency_bound"]),
            iterations=int(away["iterations"]),
            pairwise_iterations=int(pair["iterations"]),
            pairwise_support=int(pair["weights"].nonzero().numel()),
        )
        print(
            f"{criterion}: support={support} weights={[round(v, 9) for v in weights]} "
            f"value={entry['value']:.12f} bound={entry['bound']:.12f} "
            f"iterations={entry['iterations']} pairwise_iterations={entry['pairwise_iterations']} "
            f"pairwise_support={entry['pairwise_support']}"
        )
        out[criterion] = entry
    return out


if __name__ == "__main__":
    main()
