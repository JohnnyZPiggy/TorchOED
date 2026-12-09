"""Gradient PCE-EIG design for exponential decay with common random numbers."""
import torch
from torchoed import gradient_design, pce_eig


def main() -> dict[str, float]:
    gen = torch.Generator().manual_seed(0)
    N, L = 1000, 100
    theta = torch.exp(0.5 * torch.randn((N, 1), generator=gen, dtype=torch.float64))
    eps = torch.randn((N, 1), generator=gen, dtype=torch.float64)
    theta_contrast = torch.exp(0.5 * torch.randn((N, L, 1), generator=gen, dtype=torch.float64))

    def objective(x: torch.Tensor) -> torch.Tensor:
        y = torch.exp(-theta * x) + 0.1 * eps

        def log_likelihood(y_obs: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
            return torch.distributions.Normal(torch.exp(-th * x), 0.1).log_prob(y_obs[:, None, :]).sum(-1)

        return pce_eig(log_likelihood, theta, y, theta_contrast)["eig"]

    res = gradient_design(
        objective,
        torch.tensor([[1.0]], dtype=torch.float64),
        lower=0.0,
        upper=5.0,
        steps=300,
        lr=0.05,
    )
    x_grad = float(res["design"].item())
    val_grad = float(res["value"])

    grid = torch.linspace(0.0, 5.0, 501, dtype=torch.float64)
    with torch.no_grad():
        grid_vals = torch.tensor([float(objective(g.view(1, 1))) for g in grid], dtype=torch.float64)
    idx = int(torch.argmax(grid_vals))
    x_grid = float(grid[idx])
    val_grid = float(grid_vals[idx])

    print(f"{'method':<12} {'x':>10} {'pce_eig':>14}")
    print(f"{'gradient':<12} {x_grad:10.6f} {val_grad:14.10f}")
    print(f"{'grid_501':<12} {x_grid:10.6f} {val_grid:14.10f}")
    return {
        "x_grad": x_grad,
        "val_grad": val_grad,
        "x_grid": x_grid,
        "val_grid": val_grid,
    }


if __name__ == "__main__":
    main()
