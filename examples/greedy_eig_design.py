"""Greedy sequential linear-Gaussian EIG design selection."""
import torch

from torchoed import full_factorial, greedy_eig_design, polynomial_features


def main():
    eye = torch.eye(2, dtype=torch.float64)
    hand = greedy_eig_design(eye, eye, 2, noise_sd=1.0)
    print(f"hand case: ids={hand['ids'].tolist()}, eig={float(hand['eig']):.6f}")

    X = full_factorial([3, 3]).to(torch.float64)
    F = polynomial_features(X, degree=1)
    grid = greedy_eig_design(F, torch.eye(F.shape[1], dtype=torch.float64), 4, noise_sd=1.0)
    print(f"3x3 linear grid: ids={grid['ids'].tolist()}, eig={float(grid['eig']):.6f}")
    return hand, grid


if __name__ == "__main__":
    main()
