"""Tests for frequency-domain D-optimal input spectrum design (§211)."""

import math
import pytest
import torch

from torchoed.solvers.input_design import input_spectrum_design


def test_independent_fim_oracle() -> None:
    gen = torch.Generator().manual_seed(211)
    b = torch.randn((2,), generator=gen, dtype=torch.float64)
    f = torch.tensor([-0.6, 0.2], dtype=torch.float64)  # roots ~ 0.3 ± 0.33i, |z| < 1
    om = torch.linspace(0.1, math.pi - 0.1, 16, dtype=torch.float64)
    sigma = 0.7
    res = input_spectrum_design(b, f, omegas=om, sigma=sigma, max_iter=50)
    w, info = res["weights"], res["information"]
    assert isinstance(w, torch.Tensor) and isinstance(info, torch.Tensor)

    theta = torch.cat([b, f])
    def _g_ri(th: torch.Tensor) -> torch.Tensor:
        z1 = torch.exp((-1j) * om)
        z2 = z1 * z1
        bv = th[0] * z1 + th[1] * z2
        fv = 1.0 + th[2] * z1 + th[3] * z2
        g = bv / fv
        return torch.stack([g.real, g.imag], dim=1)

    jac = torch.autograd.functional.jacobian(_g_ri, theta)  # (m, 2, p)
    ref = torch.einsum("m,mrp,mrq->pq", w, jac, jac) / (sigma * sigma)
    rel_err = float((info - ref).abs().max() / ref.abs().max())
    assert rel_err <= 1e-12
    d_vals = torch.einsum("pq,mrp,mrq->m", torch.linalg.inv(info), jac, jac) / (sigma * sigma)
    assert abs(float(torch.dot(w, d_vals)) - 4.0) <= 1e-10


def test_fir_oracle() -> None:
    res = input_spectrum_design(
        torch.tensor([1.0, 0.5], dtype=torch.float64),
        torch.empty((0,), dtype=torch.float64),
        sigma=1.0,
    )
    assert abs(math.exp(float(res["value"])) - 1.0) <= 1e-6
    assert float(res["efficiency_bound"]) >= 1.0 - 1e-6


def test_oe_oracle() -> None:
    om_grid = math.pi * (torch.arange(1, 64, dtype=torch.float64) - 0.5) / 63.0
    om_star = math.acos((math.sqrt(153.0) - 5.0) / 8.0)
    om = torch.cat([om_grid, torch.tensor([om_star], dtype=torch.float64)])
    res = input_spectrum_design(
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([-0.5], dtype=torch.float64),
        omegas=om, sigma=1.0, tol=1e-7,
    )
    det_m = math.exp(float(res["value"]))
    assert abs(det_m - 12.9530366329166879) / 12.9530366329166879 <= 1e-6
    w = res["weights"]
    assert isinstance(w, torch.Tensor) and float(w[-1]) >= 1.0 - 1e-3
    assert float(res["efficiency_bound"]) >= 1.0 - 1e-6


def test_unstable_f_raises() -> None:
    with pytest.raises(ValueError):
        input_spectrum_design(
            torch.tensor([1.0], dtype=torch.float64),
            torch.tensor([-1.5], dtype=torch.float64),
        )
