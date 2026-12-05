"""GP information-gain batch from a latent covariance, no GP library needed (P4_GATE §169)."""
import torch

from torchoed import information_batch


def main():
    x = torch.linspace(0, 1, 12, dtype=torch.float64)[:, None]
    K = torch.exp(-torch.cdist(x, x).square() / (2 * 0.2**2))  # RBF latent covariance, length scale 0.2
    noise_variance = 0.01
    result = information_batch(K, noise_variance, 4, generator=torch.Generator().manual_seed(0))
    print(f"batch ids {result['ids'].tolist()} at x = {[round(v, 4) for v in x[result['ids'], 0].tolist()]}")
    print(f"information gain 0.5 log det(I + K_BB / noise) = {result['gain']:.10f}")
    return dict(K=K, noise_variance=noise_variance, result=result)


if __name__ == "__main__":
    main()
