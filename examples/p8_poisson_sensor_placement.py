"""Pure-torch 2-D Poisson D-optimal sensor placement example (P8, §198)."""
from __future__ import annotations

import time
import torch

from torchoed import sensor_logdet_bounds, sensor_placement


def build_poisson_problem(
    n_grid: int = 24, m_grid: int = 10, ell: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build U = L G^T, K = U^T U, and sensor coordinates on [0, 1]^2."""
    h = 1.0 / (n_grid + 1)
    n = n_grid * n_grid
    diag = torch.full((n_grid,), 2.0, dtype=torch.float64)
    off = torch.full((n_grid - 1,), -1.0, dtype=torch.float64)
    t1d = (torch.diag(diag) + torch.diag(off, 1) + torch.diag(off, -1)) / (h * h)
    eye_g = torch.eye(n_grid, dtype=torch.float64)
    a_fd = torch.kron(t1d, eye_g) + torch.kron(eye_g, t1d)

    sub = torch.linspace(1, n_grid - 2, m_grid, dtype=torch.float64).round().to(torch.long)
    gx, gy = torch.meshgrid(sub, sub, indexing="ij")
    sensor_nodes = (gx * n_grid + gy).reshape(-1)
    coords = torch.stack(((gx + 1) * h, (gy + 1) * h), dim=-1).reshape(-1, 2).to(torch.float64)

    rhs = torch.zeros((n, sensor_nodes.numel()), dtype=torch.float64)
    rhs[sensor_nodes, torch.arange(sensor_nodes.numel())] = 1.0
    gt = torch.linalg.solve(a_fd, rhs)
    prior_prec_sqrt = torch.eye(n, dtype=torch.float64) + (ell * ell) * a_fd
    u_mat = torch.linalg.solve(prior_prec_sqrt, gt)
    k_mat = u_mat.T @ u_mat
    return u_mat, k_mat, coords


def _subset_psi(k_mat: torch.Tensor, idx: torch.Tensor, sigma: float) -> float:
    k = idx.numel()
    eye_k = torch.eye(k, dtype=k_mat.dtype, device=k_mat.device)
    k_sub = k_mat.index_select(0, idx).index_select(1, idx)
    return float(torch.linalg.slogdet(eye_k + (1.0 / (sigma * sigma)) * k_sub).logabsdet)


def main(seed: int = 0) -> dict[str, object]:
    """Solve 2-D Poisson sensor placement (k=10 of m=100, n=576) and return summary."""
    t0 = time.perf_counter()
    sigma, k, n_random = 0.01, 10, 100
    u_mat, k_mat, coords = build_poisson_problem()
    m = k_mat.shape[0]

    res = sensor_placement(k_mat, k=k, sigma=sigma)
    weights = res["weights"]
    relaxed_psi = float(res["value"])
    relaxed_gap = float(res["gap"])
    eig_nats = 0.5 * relaxed_psi

    top10_idx = torch.topk(weights, k=k).indices
    top10_psi = _subset_psi(k_mat, top10_idx, sigma)
    top10_coords = [(round(float(coords[i, 0]), 4), round(float(coords[i, 1]), 4)) for i in top10_idx.tolist()]

    gen = torch.Generator().manual_seed(seed)
    rand_vals = torch.tensor(
        [_subset_psi(k_mat, torch.randperm(m, generator=gen)[:k], sigma) for _ in range(n_random)],
        dtype=torch.float64,
    )
    bounds = sensor_logdet_bounds(u_mat, weights, sigma=sigma, generator=torch.Generator().manual_seed(seed + 1))

    return {
        "n_params": u_mat.shape[0],
        "m_candidates": m,
        "k_sensors": k,
        "sigma": sigma,
        "relaxed_psi": relaxed_psi,
        "relaxed_gap": relaxed_gap,
        "eig_nats": eig_nats,
        "top10_indices": top10_idx.tolist(),
        "top10_coords": top10_coords,
        "top10_psi": top10_psi,
        "random_best_psi": float(rand_vals.max()),
        "random_median_psi": float(rand_vals.median()),
        "bounds_lower": float(bounds["lower"]),
        "bounds_upper": float(bounds["upper"]),
        "bounds_delta": float(bounds["delta"]),
        "runtime_s": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    summary = main()
    for key, val in summary.items():
        print(f"{key}: {val}")
