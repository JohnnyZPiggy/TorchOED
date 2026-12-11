"""Tests for wasserstein_robust_design(method='mirror_prox') (§225)."""

import math

import pytest
import torch

from torchoed.solvers.wasserstein import wasserstein_nature, wasserstein_robust_design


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


def test_section_227_adaptive_oracle():
    b = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    x = torch.arange(51, dtype=torch.float64) / 10.0
    ex = torch.exp(-b[:, None] * x[None, :])
    F = torch.stack([ex, -x[None, :] * ex], dim=-1)
    logdet_opt = torch.tensor(
        [0.1353352832366127, 0.033833820809153176, 0.008458455202288294], dtype=torch.float64
    ).log()
    pi = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
    cost = (b[:, None] - b[None, :]).abs()
    for eps, tau_star in ((0.25, -0.2183139), (0.0, -0.1560826)):
        res = wasserstein_robust_design(F, logdet_opt, pi, cost, eps, delta=0.005, iters=2000, method="mirror_prox")
        assert res["value"] <= tau_star + 1e-6
        assert tau_star <= res["upper"] + 1e-6
        assert res["gap_bound"] <= res["rate_bound"] + 1e-12
        assert isinstance(res["halvings"], int) and res["halvings"] >= 0


def test_section_227_brute_force_tiny():
    F = torch.tensor([[[1.0], [2.0], [0.5]], [[2.0], [0.5], [1.5]]], dtype=torch.float64)
    f2 = F.squeeze(-1).square()
    logdet_opt = f2.max(dim=1).values.log()
    pi = torch.tensor([0.5, 0.5], dtype=torch.float64)
    cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    delta = 0.01
    floor = delta / 3.0
    g = torch.arange(1001, dtype=torch.float64) / 1000.0
    w0, w1 = torch.meshgrid(g, g, indexing="ij")
    w2 = 1.0 - w0 - w1
    mask = (w0 >= floor) & (w1 >= floor) & (w2 >= floor)
    W = torch.stack([w0[mask], w1[mask], w2[mask]], dim=-1)
    ell = torch.log(W @ f2.T) - logdet_opt[None, :]
    for eps in (0.0, 0.3):
        # Exact 2-scenario nature formula, cross-checked against wasserstein_nature on the maximizer and sample points.
        vals = 0.5 * (ell[:, 0] + ell[:, 1]) - min(0.5, eps) * (ell[:, 0] - ell[:, 1]).abs()
        best_idx = int(torch.argmax(vals).item())
        grid_max = float(wasserstein_nature(ell[best_idx], pi, cost, eps)["value"])
        assert grid_max == pytest.approx(float(vals[best_idx].item()), abs=1e-14)
        for idx in (0, len(W) // 3, (2 * len(W)) // 3):
            assert float(wasserstein_nature(ell[idx], pi, cost, eps)["value"]) == pytest.approx(float(vals[idx].item()), abs=1e-14)
        res = wasserstein_robust_design(F, logdet_opt, pi, cost, eps, delta=delta, iters=1000, method="mirror_prox")
        assert grid_max <= res["upper"] + 1e-9
        assert res["value"] <= grid_max + 1e-3


def test_section_227_fixed_step_regression():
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
    for eps, (v_ref, u_ref, g_ref) in (
        (0.25, (-0.22885706651175558, -0.21065346141638985, 0.03196209298770536)),
        (0.0, (-0.16640893428190423, -0.1538709783311345, 0.025553727300417828)),
    ):
        res = wasserstein_robust_design(F, logdet_opt, pi, cost, eps, delta=delta, iters=2000, step=1e8 / L, method="mirror_prox")
        assert res["value"] == pytest.approx(v_ref, abs=1e-12)
        assert res["upper"] == pytest.approx(u_ref, abs=1e-12)
        assert res["gap_bound"] == pytest.approx(g_ref, abs=1e-12)
        assert res["halvings"] == 0
