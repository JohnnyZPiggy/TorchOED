"""E-optimal quadratic design on [-1, 1] with e_optimal_design (P5 gate §177)."""
import torch
from torchoed import e_optimal_design


def main() -> dict[str, float | int | tuple[float, float, float]]:
    x = torch.arange(-10, 11, dtype=torch.float64) / 10.0
    F = torch.stack([torch.ones_like(x), x, x**2], dim=1)
    r = e_optimal_design(F, tol=1e-3, max_iter=200_000)
    w = r["weights"]
    masses = tuple(float(w[(x - c).abs() <= 0.15].sum()) for c in (-1.0, 0.0, 1.0))
    out = {
        "value": float(r["value"]),
        "upper": float(r["upper"]),
        "efficiency_bound": float(r["efficiency_bound"]),
        "iterations": int(r["iterations"]),
        "masses": masses,
    }
    print(
        f"value={out['value']:.6f} upper={out['upper']:.6f} "
        f"efficiency_bound={out['efficiency_bound']:.6f} iterations={out['iterations']}"
    )
    print(
        f"masses near (-1, 0, 1): ({masses[0]:.4f}, {masses[1]:.4f}, {masses[2]:.4f}) "
        "vs oracle (0.2000, 0.6000, 0.2000)"
    )
    return out


if __name__ == "__main__":
    main()
