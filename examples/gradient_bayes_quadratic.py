"""Gradient Bayesian D-optimal design for quadratic regression vs brute-force grid."""
import math
import torch
from torchoed import gradient_design, linear_gaussian_eig


def _features(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((torch.ones_like(x), x, x * x), dim=-1)


def main() -> dict:
    eye = torch.eye(3, dtype=torch.float64)
    objective = lambda x: linear_gaussian_eig(_features(x), eye)

    starts = []
    for s in range(8):
        x0 = 2 * torch.rand(3, generator=torch.Generator().manual_seed(s), dtype=torch.float64) - 1
        res = gradient_design(objective, x0, steps=500, lr=0.05)
        design = torch.sort(res["design"]).values.tolist()
        starts.append({"seed": s, "design": design, "value": float(res["value"])})

    best = max(starts, key=lambda r: r["value"])

    grid = torch.linspace(-1.0, 1.0, 201, dtype=torch.float64)
    f_grid = _features(grid)
    outer = f_grid[:, :, None] * f_grid[:, None, :]  # (201, 3, 3)
    grid_best_val, grid_best_x = -math.inf, None
    for i in range(len(grid)):
        j, k = torch.triu_indices(len(grid) - i, len(grid) - i)
        M = eye + outer[i] + outer[i + j] + outer[i + k]
        vals = torch.linalg.slogdet(M).logabsdet / 2
        idx = int(torch.argmax(vals))
        v = float(vals[idx])
        if v > grid_best_val:
            grid_best_val = v
            grid_best_x = [float(grid[i]), float(grid[i + int(j[idx])]), float(grid[i + int(k[idx])])]

    exact_bayes = 0.5 * math.log(26.0)
    exact_classical = 0.5 * math.log(24.0)

    print(f"{'row':<18} {'design':<36} {'value':>14}")
    for r in starts:
        pts = "(" + ", ".join(f"{v:+.6f}" for v in r["design"]) + ")"
        print(f"seed={r['seed']:<13} {pts:<36} {r['value']:14.12f}")
    print(f"{'best_gradient':<18} {str([round(v, 6) for v in best['design']]):<36} {best['value']:14.12f}")
    print(f"{'brute_force_grid':<18} {str([round(v, 6) for v in grid_best_x]):<36} {grid_best_val:14.12f}")
    print(f"{'exact_(-1,1,1)':<18} {'(-1, 1, 1)  det=26':<36} {exact_bayes:14.12f}")
    print(f"{'classical_(-1,0,1)':<18} {'(-1, 0, 1)  det=24':<36} {exact_classical:14.12f}")
    return {
        "starts": starts,
        "best": best,
        "grid_max": grid_best_val,
        "grid_argmax": grid_best_x,
        "exact_bayes": exact_bayes,
        "exact_classical": exact_classical,
    }


if __name__ == "__main__":
    main()
