"""Tests for first-order population Fisher information (§207)."""

from __future__ import annotations

import pytest
import torch

from torchoed.operators.population import population_fim


def _one_comp_iv(t: torch.Tensor, beta: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cl, vol = beta[0] * b[0].exp(), beta[1] * b[1].exp()
    return torch.exp(-(cl / vol) * t) / vol


def test_one_compartment_oracle() -> None:
    t = torch.tensor([0.5, 2.0], dtype=torch.float64)
    beta = torch.tensor([1.0, 1.0], dtype=torch.float64)
    omega2 = torch.tensor([0.1, 0.1], dtype=torch.float64)
    fim = population_fim(_one_comp_iv, t, beta, omega2, sigma_add2=0.01, reduced=True)

    a_ref = torch.tensor([[6.010684246122, 1.049825498597], [1.049825498597, 4.968289020884]], dtype=torch.float64)
    b_ref = torch.tensor(
        [
            [18.064162553287, 0.551066788752, 114.381918885690],
            [0.551066788752, 12.341947897520, 119.484304181499],
            [114.381918885690, 119.484304181499, 2171.851135825155],
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(fim[:2, :2], a_ref, atol=1e-11, rtol=0.0)
    torch.testing.assert_close(fim[2:, 2:], b_ref, atol=1e-11, rtol=0.0)
    assert torch.equal(fim[:2, 2:], torch.zeros((2, 3), dtype=torch.float64))
    assert torch.equal(fim[2:, :2], torch.zeros((3, 2), dtype=torch.float64))
    torch.testing.assert_close(
        torch.linalg.det(fim[2:, 2:]), torch.tensor(79245.286034324533, dtype=torch.float64), rtol=1e-12, atol=0.0
    )


def test_full_and_reduced_against_hessian_oracle() -> None:
    gen, n, b0 = torch.Generator().manual_seed(207), 3, torch.zeros(2, dtype=torch.float64)
    for _ in range(5):
        t = 0.2 + 3.6 * torch.rand(n, generator=gen, dtype=torch.float64)
        beta = 0.5 + 1.5 * torch.rand(2, generator=gen, dtype=torch.float64)
        omega2 = 0.05 + 0.25 * torch.rand(2, generator=gen, dtype=torch.float64)
        sa = float(0.005 + 0.045 * torch.rand((), generator=gen, dtype=torch.float64))
        sp = float(0.005 + 0.045 * torch.rand((), generator=gen, dtype=torch.float64))

        fim_full = population_fim(_one_comp_iv, t, beta, omega2, sigma_add2=sa, sigma_prop2=sp, residual="combined", reduced=False)
        fim_red = population_fim(_one_comp_iv, t, beta, omega2, sigma_add2=sa, sigma_prop2=sp, residual="combined", reduced=True)
        psi = torch.cat([beta, omega2, torch.tensor([sa, sp], dtype=torch.float64)])

        def _mu_v(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            mu_p = _one_comp_iv(t, p[:2], b0)
            l_p = torch.autograd.functional.jacobian(lambda b: _one_comp_iv(t, p[:2], b), b0, create_graph=True)
            assert isinstance(l_p, torch.Tensor)
            return mu_p, (l_p * p[2:4]) @ l_p.T + torch.diag(p[4] + p[5] * mu_p.square())

        mu0, v0 = _mu_v(psi)
        mu_det, chol0 = mu0.detach(), torch.linalg.cholesky(v0).detach()
        hess_sum = torch.zeros((6, 6), dtype=torch.float64)
        for sign in (-1.0, 1.0):
            for i in range(n):
                y_sig = mu_det + sign * (n**0.5) * chol0[:, i]
                def _ll(p: torch.Tensor, y: torch.Tensor = y_sig) -> torch.Tensor:
                    m, v = _mu_v(p)
                    d = y - m
                    return -0.5 * (torch.logdet(v) + d @ torch.linalg.solve(v, d))
                h = torch.autograd.functional.hessian(_ll, psi)
                assert isinstance(h, torch.Tensor)
                hess_sum = hess_sum - h
        torch.testing.assert_close(fim_full, hess_sum / (2 * n), rtol=1e-10, atol=1e-12)

        p_inv = torch.linalg.inv(v0.detach())
        j_b = torch.autograd.functional.jacobian(lambda bet: _one_comp_iv(t, bet, b0), beta)
        l_b = torch.autograd.functional.jacobian(lambda b: _one_comp_iv(t, beta, b), b0)
        assert isinstance(j_b, torch.Tensor) and isinstance(l_b, torch.Tensor)
        ds = [torch.outer(l_b[:, 0], l_b[:, 0]), torch.outer(l_b[:, 1], l_b[:, 1]), torch.eye(n, dtype=torch.float64), torch.diag(mu_det.square())]
        b_indep = torch.tensor([[0.5 * torch.trace(p_inv @ dk @ p_inv @ dl) for dl in ds] for dk in ds], dtype=torch.float64)
        torch.testing.assert_close(fim_red, torch.block_diag(j_b.T @ p_inv @ j_b, b_indep), rtol=1e-12, atol=1e-12)


def test_identifiability_and_time_gradient() -> None:
    beta = torch.tensor([1.0, 1.0], dtype=torch.float64)
    omega2 = torch.tensor([0.1, 0.1], dtype=torch.float64)
    t_two = torch.tensor([0.5, 2.0], dtype=torch.float64, requires_grad=True)
    fim_two = population_fim(_one_comp_iv, t_two, beta, omega2, sigma_add2=0.01)
    assert float(torch.linalg.eigvalsh(fim_two.detach()).min()) > 2.0
    (grad_ag,) = torch.autograd.grad(torch.logdet(fim_two), t_two)
    h, t0 = 1e-6, t_two.detach()
    grad_fd = torch.tensor(
        [
            float(
                (
                    torch.logdet(population_fim(_one_comp_iv, t0 + h * e, beta, omega2, sigma_add2=0.01))
                    - torch.logdet(population_fim(_one_comp_iv, t0 - h * e, beta, omega2, sigma_add2=0.01))
                ).detach()
            ) / (2.0 * h)
            for e in torch.eye(2, dtype=torch.float64)
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(grad_ag, grad_fd, rtol=1e-6, atol=1e-8)

    fim_one = population_fim(_one_comp_iv, torch.tensor([1.0], dtype=torch.float64), beta, omega2, sigma_add2=0.01)
    assert int(torch.linalg.matrix_rank(fim_one, rtol=1e-10)) == 2
    fim_sum = sum(
        population_fim(_one_comp_iv, torch.tensor([tv], dtype=torch.float64), beta, omega2, sigma_add2=0.01)
        for tv in (0.0, 1.0, 2.0)
    )
    assert isinstance(fim_sum, torch.Tensor) and int(torch.linalg.matrix_rank(fim_sum, rtol=1e-10)) == 5


def test_validation_errors() -> None:
    t, beta, omega2 = torch.tensor([0.5, 2.0], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64), torch.tensor([0.1, 0.1], dtype=torch.float64)
    with pytest.raises(ValueError, match="residual"):
        population_fim(_one_comp_iv, t, beta, omega2, sigma_add2=0.01, residual="foo")
    with pytest.raises(ValueError, match="sigma_add2"):
        population_fim(_one_comp_iv, t, beta, omega2, sigma_add2=0.0, residual="additive")
