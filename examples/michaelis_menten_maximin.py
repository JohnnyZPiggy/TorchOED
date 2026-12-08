"""Michaelis-Menten standardized maximin D-optimal design for b in [1/2, 2] (P9 gate §176)."""
import math
import torch
from torchoed import maximin_design


def _mm_features(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    bx = b + x
    return torch.stack([x / bx, -x / (bx * bx)], dim=-1)


def main() -> dict:
    x = torch.arange(1, 2001, dtype=torch.float64) / 2000.0
    F = torch.stack([_mm_features(x, torch.tensor(b, dtype=torch.float64)) for b in (0.5, 2.0)], dim=0)
    r = maximin_design(F, "D", tol=8e-6, max_iter=15_000)
    w = r["weights"]
    idx = (w > 1e-4).nonzero(as_tuple=False).squeeze(-1)
    clusters, masses = [], []
    for i in idx.tolist():
        xi, wi = x[i].item(), w[i].item()
        if clusters and xi - clusters[-1][-1] <= 0.01:
            clusters[-1].append(xi); masses[-1].append(wi)
        else:
            clusters.append([xi]); masses.append([wi])
    centers = [sum(c * m for c, m in zip(cs, ms)) / sum(ms) for cs, ms in zip(clusters, masses)]
    cluster_masses = [sum(ms) for ms in masses]

    nz = w > 0
    xs, ws = x[nz], w[nz]
    b_grid = torch.linspace(0.5, 2.0, 10_000, dtype=torch.float64)[:, None]
    Fs = _mm_features(xs[None, :], b_grid)
    M = torch.einsum("s,bso,bsp->bop", ws, Fs, Fs)
    b1 = b_grid[:, 0]
    c_b = -torch.log(64.0 * b1 * b1 * (b1 + 1.0) ** 6)
    R = torch.exp(0.5 * (torch.linalg.slogdet(M).logabsdet - c_b)).min().item()
    R_star = 12.0 * math.sqrt(2.0) - 16.0
    print(f"support={centers} masses={cluster_masses} R={R:.12f} R_star={R_star:.12f}")
    return {"support": centers, "masses": cluster_masses, "R": R, "R_star": R_star, "iterations": r["iterations"], "reason": r["reason"]}


if __name__ == "__main__":
    main()
