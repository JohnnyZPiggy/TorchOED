"""Tests for §203 D-optimal ODE sampling-time design (#1421)."""

import math
import pytest
import torch

from torchoed.solvers.sampling import sampling_time_design


def _bateman_sensitivity(t: torch.Tensor) -> torch.Tensor:
    th1, th2 = 0.7, 0.2
    D = th1 - th2
    E, F = torch.exp(-th2 * t), torch.exp(-th1 * t)
    s1 = -th2 * (E - F) / (D * D) + th1 * t * F / D
    s2 = th1 * (E - F) / (D * D) - th1 * t * E / D
    return torch.stack((s1, s2), dim=1)


def test_exponential_closed_form_oracle():
    b = 0.5
    def sens(t: torch.Tensor) -> torch.Tensor:
        eb = torch.exp(-b * t)
        return torch.stack((eb, -t * eb), dim=1)

    tg = torch.linspace(0.0, 8.0, 100_000, dtype=torch.float64)
    eb = torch.exp(-b * tg)
    S0 = 1.01 * float(torch.stack((eb, -tg * eb), dim=1).norm(dim=-1).max())
    S1 = 1.01 * float(torch.stack((-b * eb, -(1.0 - b * tg) * eb), dim=1).norm(dim=-1).max())
    S2 = 1.01 * float(torch.stack((b * b * eb, b * (2.0 - b * tg) * eb), dim=1).norm(dim=-1).max())
    res = sampling_time_design(sens, 8.0, n_grid=801, derivative_bounds=(S0, S1, S2))
    w, times = res["weights"], res["times"]
    assert isinstance(w, torch.Tensor) and isinstance(times, torch.Tensor)
    supp = w > 1e-9
    assert torch.allclose(times[supp], torch.tensor([0.0, 2.0], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(w[supp], torch.tensor([0.5, 0.5], dtype=torch.float64), atol=1e-6)
    assert float(res["grid_efficiency_bound"]) >= 1.0 - 1e-9
    assert 0.0 < float(res["continuum_efficiency_bound"]) <= 1.0


def test_bateman_oracle_and_integration_error():
    bounds = (1.7702, 1.0100, 1.7639)
    res0 = sampling_time_design(_bateman_sensitivity, 24.0, n_grid=241, derivative_bounds=bounds)
    w0, t0 = res0["weights"], res0["times"]
    assert isinstance(w0, torch.Tensor) and isinstance(t0, torch.Tensor)
    supp = w0 > 1e-9
    assert torch.allclose(t0[supp], torch.tensor([1.2, 6.9], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(w0[supp], torch.tensor([0.5, 0.5], dtype=torch.float64), atol=1e-4)
    assert float(res0["value"]) == pytest.approx(-1.80740992935482, abs=1e-8)
    base_eff = float(res0["continuum_efficiency_bound"])
    assert 0.0 < base_eff <= 0.99964998 + 1e-9

    S_true = _bateman_sensitivity(t0)
    for delta in (1e-6, 1e-3):
        pert = lambda t, d=delta: _bateman_sensitivity(t) + d * torch.stack((torch.cos(3.0 * t), torch.sin(3.0 * t)), dim=1)
        res = sampling_time_design(pert, 24.0, n_grid=241, derivative_bounds=bounds, delta=delta)
        w = res["weights"]
        assert isinstance(w, torch.Tensor)
        M_true = S_true.T @ (w[:, None] * S_true)
        true_eff = math.exp(0.5 * (float(torch.linalg.slogdet(M_true).logabsdet) + 1.80670977391260))
        eff = float(res["continuum_efficiency_bound"])
        assert eff <= true_eff + 1e-12
        assert eff <= base_eff + 1e-12

    with pytest.raises(ValueError):
        sampling_time_design(_bateman_sensitivity, 24.0, n_grid=241, derivative_bounds=bounds, delta=-1.0)
