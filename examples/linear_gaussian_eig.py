"""Compare linear-Gaussian EIG for a 2-run design and its 4-run replicate."""
import torch
from torchoed import linear_gaussian_eig

d1 = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
d2 = d1.repeat_interleave(2, dim=0)
prior_cov = torch.eye(2, dtype=torch.float64)

eig1 = linear_gaussian_eig(d1, prior_cov).item()
eig2 = linear_gaussian_eig(d2, prior_cov).item()
print(f"D1 (2 runs) EIG: {eig1:.12f} nats")
print(f"D2 (4 runs) EIG: {eig2:.12f} nats")
print(f"Gain from doubling runs: {eig2 - eig1:.12f} nats")
