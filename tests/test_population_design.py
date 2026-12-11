"""Tests for D-optimal population PK/PD sampling design (§207 (b))."""

import math

import pytest
import torch

from torchoed.operators.population import population_fim
from torchoed.solvers.population_design import population_design


def _one_comp_iv(t: torch.Tensor, beta: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cl, vol = beta[0] * b[0].exp(), beta[1] * b[1].exp()
    return torch.exp(-(cl / vol) * t) / vol


def test_single_schedule_oracle_207() -> None:
    grid = torch.tensor([0.5, 2.0], dtype=torch.float64)
    beta = torch.tensor([1.0, 1.0], dtype=torch.float64)
    omega2 = torch.tensor([0.1, 0.1], dtype=torch.float64)
    res = population_design(_one_comp_iv, grid, 2, beta, omega2, sigma_add2=0.01, reduced=True)

    a_ref = torch.tensor([[6.010684246122, 1.049825498597], [1.049825498597, 4.968289020884]], dtype=torch.float64)
    det_a = float(torch.linalg.det(a_ref).item())
    det_b = 79245.286034324533
    val_ref = math.log(det_a * det_b)

    torch.testing.assert_close(res["weights"], torch.tensor([1.0], dtype=torch.float64), atol=1e-12, rtol=0.0)
    assert abs(float(res["value"]) - val_ref) <= 1e-9
    assert abs(float(res["efficiency_bound"]) - 1.0) <= 1e-12


def test_independent_optimality_grid() -> None:
    grid = 0.25 * torch.arange(1, 17, dtype=torch.float64)
    beta = torch.tensor([1.0, 1.0], dtype=torch.float64)
    omega2 = torch.tensor([0.1, 0.1], dtype=torch.float64)
    tol = 1e-4
    res = population_design(_one_comp_iv, grid, 2, beta, omega2, sigma_add2=0.01, reduced=True, tol=tol)

    w = res["weights"]
    scheds = res["schedules"]
    assert isinstance(w, torch.Tensor) and isinstance(scheds, torch.Tensor)
    assert scheds.shape == (120, 2)

    fims = torch.stack([population_fim(_one_comp_iv, scheds[g], beta, omega2, sigma_add2=0.01, reduced=True) for g in range(120)])
    m_indep = torch.einsum("g,gij->ij", w, fims)
    p = m_indep.shape[0]
    d_vals = torch.tensor([float(torch.trace(torch.linalg.solve(m_indep, fims[g])).item()) for g in range(120)], dtype=torch.float64)

    assert float(d_vals.max().item()) <= p / (1.0 - tol) + 1e-10
    assert abs(float(torch.dot(w, d_vals).item()) - p) <= 1e-10
    max_single = max(float(torch.linalg.slogdet(fims[g]).logabsdet.item()) for g in range(120))
    assert float(res["value"]) >= max_single - 1e-12


def test_validation_errors() -> None:
    beta = torch.tensor([1.0, 1.0], dtype=torch.float64)
    omega2 = torch.tensor([0.1, 0.1], dtype=torch.float64)
    with pytest.raises(ValueError):
        population_design(_one_comp_iv, torch.tensor([0.5, 2.0], dtype=torch.float64), 0, beta, omega2, sigma_add2=0.01)
    with pytest.raises(ValueError):
        population_design(_one_comp_iv, torch.tensor([0.5, 0.5, 2.0], dtype=torch.float64), 2, beta, omega2, sigma_add2=0.01)
