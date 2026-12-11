"""Tests for Burg mirror descent in approximate_design (docs/P5_GATE.md §220)."""

import math

import pytest
import torch

from torchoed import approximate_design


def _quad_design_matrix() -> torch.Tensor:
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x * x), dim=1)


def _phi(F: torch.Tensor, w: torch.Tensor, criterion: str) -> float:
    M = F.mT @ (w[:, None] * F)
    L = torch.linalg.cholesky(M)
    if criterion == "D":
        return float(-2.0 * L.diagonal().log().sum().item())
    eye = torch.eye(F.shape[1], dtype=F.dtype, device=F.device)
    return float(torch.linalg.solve_triangular(L, eye, upper=False).square().sum().item())


def test_section_220_gate_oracle() -> None:
    F = _quad_design_matrix()
    w1_ref = torch.tensor(
        [0.259144689626248, 0.155514303195716, 0.170682014356073, 0.155514303195716, 0.259144689626248],
        dtype=torch.float64,
    )
    w2_ref = torch.tensor(
        [0.286086253225945, 0.132219193411953, 0.163389106724204, 0.132219193411953, 0.286086253225945],
        dtype=torch.float64,
    )
    r1 = approximate_design(F, "D", method="mirror", max_iter=1, tol=0.0)
    r2 = approximate_design(F, "D", method="mirror", max_iter=2, tol=0.0)
    assert float((r1["weights"] - w1_ref).abs().max()) <= 1e-13
    assert float((r2["weights"] - w2_ref).abs().max()) <= 1e-13

    rd = approximate_design(F, "D", method="mirror", tol=1e-3, max_iter=100_000)
    assert rd["efficiency_bound"] >= 0.999
    assert float((rd["weights"] - torch.tensor([1 / 3, 0.0, 1 / 3, 0.0, 1 / 3], dtype=torch.float64)).abs().max()) <= 0.02

    ra = approximate_design(F, "A", method="mirror", tol=1e-3, max_iter=100_000)
    assert ra["efficiency_bound"] >= 0.999
    assert float((ra["weights"] - torch.tensor([0.25, 0.0, 0.5, 0.0, 0.25], dtype=torch.float64)).abs().max()) <= 0.03


def test_monotone_descent_rate_and_certificate() -> None:
    m = 300
    for seed, p in ((0, 3), (5, 5), (2, 3), (3, 5), (4, 3)):
        gen = torch.Generator().manual_seed(seed)
        F = torch.randn((m, p), generator=gen, dtype=torch.float64)
        w0 = torch.full((m,), 1.0 / m, dtype=torch.float64)
        for crit in ("D", "A"):
            w = w0.clone()
            prev = _phi(F, w, crit)
            phi0 = prev
            for _ in range(300):
                res1 = approximate_design(F, crit, method="mirror", max_iter=1, tol=0.0, initial_weights=w)
                w = res1["weights"]
                cur = _phi(F, w, crit)
                assert cur <= prev + 1e-12
                prev = cur
            phi_300 = prev

            ref = approximate_design(F, crit, method="multiplicative", tol=1e-10, max_iter=200_000)
            phi_star = -float(ref["value"])
            if crit == "D":
                res_3k = approximate_design(F, crit, method="mirror", max_iter=2700, tol=0.0, initial_weights=w)
            else:
                res_3k = approximate_design(F, crit, method="mirror", max_iter=3000, tol=0.0)
            phi_3k = -float(res_3k["value"])
            assert phi_3k >= phi_star - 1e-9 * max(1.0, abs(phi_star))
            assert phi_3k <= phi_300 + 1e-12

            if crit == "D":
                assert phi_3k - phi_star <= (phi0 - phi_star) / 3000.0 + m * math.log(3000.0) / 3000.0
                true_eff = math.exp((phi_star - phi_3k) / p)
            else:
                true_eff = phi_star / phi_3k
            assert res_3k["efficiency_bound"] <= true_eff + 1e-12


def test_relative_smoothness_inequality() -> None:
    for seed, (m, p) in enumerate(((12, 3), (20, 4), (30, 6))):
        gen = torch.Generator().manual_seed(2210 + seed)
        F = torch.randn((m, p), generator=gen, dtype=torch.float64)
        for _ in range(200):
            w = torch.rand(m, generator=gen, dtype=torch.float64).clamp_min(1e-3)
            w = w / w.sum()
            v = torch.rand(m, generator=gen, dtype=torch.float64).clamp_min(1e-3)
            v = v / v.sum()
            M = F.mT @ (w[:, None] * F)
            L = torch.linalg.cholesky(M)
            W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
            g = -W.square().sum(1)
            phi_w = float(-2.0 * L.diagonal().log().sum().item())
            phi_v = _phi(F, v, "D")
            dh = float((v / w - torch.log(v / w) - 1.0).sum().item())
            assert phi_v <= phi_w + float((g * (v - w)).sum().item()) + dh + 1e-10


def test_mirror_validation() -> None:
    F = _quad_design_matrix()
    with pytest.raises(ValueError):
        approximate_design(F, "I", B=torch.eye(3, dtype=torch.float64), method="mirror")
