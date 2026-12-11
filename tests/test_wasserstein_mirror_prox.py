"""Tests for wasserstein_robust_design(method='mirror_prox') (§225)."""

import math

import pytest
import torch

from torchoed.solvers.wasserstein import wasserstein_robust_design


def _lipschitz_L(F: torch.Tensor, delta: float) -> float:
    _, N, p = F.shape
    R = float((F * F).sum(-1).max().item())
    mu = float(torch.linalg.eigvalsh((delta / N) * (F.transpose(-1, -2) @ F)).min().item())
    G = (R / p) / mu
    H = (R * R / p) / (mu * mu)
    return 0.5 * (H + math.sqrt(H * H + 4.0 * G * G))


def _omega(N: int, pi: torch.Tensor, cost: torch.Tensor, eps: float) -> float:
    S = pi.numel()
    active = pi > 0
    pi_a, cost_a = pi[active], cost[active]
    c_avg = float((pi_a[:, None] * cost_a).sum().item()) / S
    rho = 0.0 if eps == 0.0 else (1.0 if (math.isinf(eps) or c_avg == 0.0) else min(1.0, eps / (2.0 * c_avg)))
    eye_a = torch.eye(S, dtype=pi.dtype)[active]
    gamma0 = (1.0 - rho) * (pi_a[:, None] * eye_a) + rho * (pi_a[:, None] / S)
    kept = (cost_a == 0.0) if eps == 0.0 else torch.ones_like(cost_a, dtype=torch.bool)
    min_row = torch.where(kept, gamma0, gamma0.new_full((), float("inf"))).min(dim=-1).values
    return math.log(N) + float((pi_a * torch.log(pi_a / min_row)).sum().item())


def test_section_225_oracle():
    b = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    x = torch.arange(51, dtype=torch.float64) / 10.0
    ex = torch.exp(-b[:, None] * x[None, :])
    F = torch.stack([ex, -x[None, :] * ex], dim=-1)
    logdet_opt = torch.tensor(
        [0.1353352832366127, 0.033833820809153176, 0.008458455202288294], dtype=torch.float64
    ).log()
    pi = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
    cost = (b[:, None] - b[None, :]).abs()
    delta = 0.005
    L = _lipschitz_L(F, delta)

    for eps, tau0, val_floor in [
        (0.25, -0.2173139365304256, -0.23),
        (0.0, -0.15451791025884336, -0.17),
    ]:
        res = wasserstein_robust_design(
            F, logdet_opt, pi, cost, eps, delta=delta, iters=2000, step=1e8 / L, method="mirror_prox"
        )
        assert res["value"] <= tau0 <= res["upper"]
        assert res["gap_bound"] <= 0.04
        assert res["value"] >= val_floor


def test_certificate_validity_and_proved_rate():
    g = torch.Generator().manual_seed(225)
    for S, eps in ((2, 0.0), (3, 0.2), (4, math.inf)):
        N, p, delta = 8, 2, 0.5
        F = torch.randn((S, N, p), generator=g, dtype=torch.float64)
        logdet_opt = torch.zeros(S, dtype=torch.float64)
        raw = torch.rand(S, generator=g, dtype=torch.float64) + 0.1
        pi = raw / raw.sum()
        c_raw = torch.rand((S, S), generator=g, dtype=torch.float64) + 0.1
        cost = 0.5 * (c_raw + c_raw.T)
        cost.fill_diagonal_(0.0)

        L = _lipschitz_L(F, delta)
        omega = _omega(N, pi, cost, eps)
        for T in (10, 100):
            res = wasserstein_robust_design(F, logdet_opt, pi, cost, eps, delta=delta, iters=T, method="mirror_prox")
            assert res["gap_bound"] <= L * omega / T + 1e-12

        sg = wasserstein_robust_design(F, logdet_opt, pi, cost, eps, delta=delta, iters=2_000, step=0.05)
        lo_sg, up_sg = sg["value"], sg["upper"]
        for mult in (1.0, 30.0, 300.0):
            res = wasserstein_robust_design(
                F, logdet_opt, pi, cost, eps, delta=delta, iters=100, step=mult / L, method="mirror_prox"
            )
            assert res["value"] <= up_sg + 1e-9
            assert res["upper"] >= lo_sg - 1e-9


def test_default_path_unchanged_and_bad_method():
    b = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    x = torch.arange(11, dtype=torch.float64) / 2.0
    ex = torch.exp(-b[:, None] * x[None, :])
    F = torch.stack([ex, -x[None, :] * ex], dim=-1)
    logdet_opt = torch.zeros(3, dtype=torch.float64)
    pi = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
    cost = (b[:, None] - b[None, :]).abs()

    r0 = wasserstein_robust_design(F, logdet_opt, pi, cost, 0.25, iters=50)
    r1 = wasserstein_robust_design(F, logdet_opt, pi, cost, 0.25, iters=50, method="supergradient")
    assert torch.equal(r0["weights"], r1["weights"])
    assert r0["value"] == r1["value"]
    with pytest.raises(ValueError, match="method"):
        wasserstein_robust_design(F, logdet_opt, pi, cost, 0.25, iters=10, method="unknown")
