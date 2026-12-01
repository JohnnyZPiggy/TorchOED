"""Approximate D-optimal design for a quadratic on [-1, 1], rounded to 9 runs (P3_GATE §149-§151)."""
import torch

from torchoed import approximate_design, efficient_rounding


def main():
    x = torch.linspace(-1, 1, 101, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), 1)
    design = approximate_design(F, "D", tol=1e-12)
    weights = torch.where(design["weights"] > 1e-9, design["weights"], 0.)
    runs = efficient_rounding(weights, 9)
    support = weights.nonzero().flatten().tolist()
    print("support ids:", support)
    print("weights:", [round(v, 9) for v in weights[support].tolist()])
    print("efficiency bound:", design["efficiency_bound"])
    print("run ids:", runs["ids"].tolist())
    print("rounding epsilon:", round(runs["epsilon"], 9))
    return dict(support=support, ids=runs["ids"].tolist(), bound=design["efficiency_bound"], epsilon=runs["epsilon"])


if __name__ == "__main__":
    main()
