"""Grid-free D-efficiency bound for quadratic designs on the square (P4_GATE §166)."""
import math

import torch

from torchoed import box_certificate


def main():
    levels = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    X = torch.cartesian_prod(levels, levels)
    uniform = box_certificate(X, torch.full((9,), 1 / 9, dtype=torch.float64))
    u = (105 + 5 * math.sqrt(57)) / 192
    v = (405 + 65 * math.sqrt(57)) / 1536
    kiefer = torch.tensor([1 - 2 * u + v, (u - v) / 2, v / 4], dtype=torch.float64)
    optimal = box_certificate(X, kiefer[(X != 0).sum(1)])
    for name, result in (("3x3 equal weights", uniform), ("Kiefer D-optimal", optimal)):
        print(f"{name}: max sensitivity <= {result['upper']:.6f}, "
              f"D-efficiency >= {result['efficiency_bound']:.6f}")
    return uniform, optimal


if __name__ == "__main__":
    main()
