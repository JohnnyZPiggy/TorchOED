"""Tests for randomized Nyström preconditioning in sensor_gap_bound (#2570 + A1)."""
from __future__ import annotations

import pytest
import torch

from torchoed import sensor_gap_bound


def _dense_oracle(U: torch.Tensor, w: torch.Tensor, k: int, sigma: float) -> tuple[torch.Tensor, float]:
    inv_s2 = 1.0 / (sigma * sigma)
    A = torch.eye(U.shape[0], dtype=U.dtype, device=U.device) + inv_s2 * (U * w.unsqueeze(0)) @ U.T
    g = inv_s2 * (U * torch.linalg.solve(A, U)).sum(dim=0)
    gap = float(g.topk(k).values.sum() - (w * g).sum())
    return g, gap


@pytest.mark.parametrize("rank", [5, 20])
@pytest.mark.parametrize("cg_tol", [1e-2, 1e-8])
def test_t1_dense_oracle_containment(rank: int, cg_tol: float):
    U = torch.randn(30, 50, generator=torch.Generator().manual_seed(25701), dtype=torch.float64)
    k, sigma = 5, 0.1
    w = torch.full((50,), k / 50.0, dtype=torch.float64)
    g_exact, gap_exact = _dense_oracle(U, w, k, sigma)
    out = sensor_gap_bound(
        U, w, k, sigma=sigma, cg_tol=cg_tol, precond_rank=rank,
        generator=torch.Generator().manual_seed(25702),
    )
    tol = 1e-10 * g_exact.abs().clamp_min(1.0)
    assert bool((out["grad_lower"] <= g_exact + tol).all())
    assert bool((g_exact <= out["grad_upper"] + tol).all())
    assert out["gap"] >= gap_exact - 1e-10 * max(1.0, abs(gap_exact))


def test_t2_deterministic_pcg_gain():
    n, m, k, sigma = 120, 180, 10, 0.01
    G = torch.randn(n, m, generator=torch.Generator().manual_seed(25703), dtype=torch.float64)
    U = torch.logspace(0, -4, n, dtype=torch.float64).sqrt().unsqueeze(1) * G
    w = torch.full((m,), k / m, dtype=torch.float64)
    base = sensor_gap_bound(U, w, k, sigma=sigma, cg_tol=1e-5, precond_rank=0)
    prec = sensor_gap_bound(
        U, w, k, sigma=sigma, cg_tol=1e-5, precond_rank=n // 2,
        generator=torch.Generator().manual_seed(25704),
    )
    # Recorded counts (AMD Ryzen 7 4800H, float64): base (ell=0) = 349, precond (ell=60) = 77 (0.221x)
    assert prec["cg_iterations"] <= 0.5 * base["cg_iterations"]


def test_t3_full_rank_and_invalid_rank():
    U = torch.randn(30, 50, generator=torch.Generator().manual_seed(25701), dtype=torch.float64)
    k, sigma = 5, 0.1
    w = torch.full((50,), k / 50.0, dtype=torch.float64)
    g_exact, gap_exact = _dense_oracle(U, w, k, sigma)
    out = sensor_gap_bound(
        U, w, k, sigma=sigma, cg_tol=1e-8, precond_rank=U.shape[0],
        generator=torch.Generator().manual_seed(25705),
    )
    tol = 1e-10 * g_exact.abs().clamp_min(1.0)
    assert bool((out["grad_lower"] <= g_exact + tol).all())
    assert bool((g_exact <= out["grad_upper"] + tol).all())
    assert out["gap"] >= gap_exact - 1e-10 * max(1.0, abs(gap_exact))
    with pytest.raises(ValueError):
        sensor_gap_bound(U, w, k, sigma=sigma, precond_rank=-1)


@pytest.mark.parametrize("rank", [1, 2])
def test_t4_zero_sketch_fallback_witness(rank: int):
    U = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    w = torch.tensor([1.0, 0.0], dtype=torch.float64)
    out = sensor_gap_bound(
        U, w, 1, sigma=1.0, precond_rank=rank,
        generator=torch.Generator().manual_seed(25706),
    )
    g_exact = torch.tensor([0.0, 1.0], dtype=torch.float64)
    assert bool(torch.isfinite(out["grad_lower"]).all()) and bool(torch.isfinite(out["grad_upper"]).all())
    assert bool((out["grad_lower"] <= out["grad_upper"]).all())
    assert bool((out["grad_lower"] <= g_exact + 1e-12).all())
    assert bool((g_exact <= out["grad_upper"] + 1e-12).all())
    assert abs(out["gap"] - 1.0) <= 1e-12


def test_t5_rank_deficient_nonzero_n():
    U = torch.eye(2, dtype=torch.float64)
    w = torch.tensor([1.0, 0.0], dtype=torch.float64)
    out = sensor_gap_bound(
        U, w, 1, sigma=1.0, precond_rank=2,
        generator=torch.Generator().manual_seed(25707),
    )
    g_exact = torch.tensor([0.5, 1.0], dtype=torch.float64)
    tol = 1e-10 * g_exact.abs().clamp_min(1.0)
    assert bool((out["grad_lower"] <= g_exact + tol).all())
    assert bool((g_exact <= out["grad_upper"] + tol).all())
    assert out["gap"] >= 0.5 - 1e-10
