"""Tests for frequency-domain D-optimal input spectrum design (§211)."""

import cmath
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


def test_l_criterion_gate_oracle() -> None:
    b, f = torch.tensor([1.0], dtype=torch.float64), torch.tensor([-0.5], dtype=torch.float64)
    om_grid = math.pi * (torch.arange(1, 65, dtype=torch.float64) - 0.5) / 64.0
    om = torch.cat([om_grid, torch.tensor([0.518355330562], dtype=torch.float64)])
    res = input_spectrum_design(b, f, omegas=om, sigma=1.0, criterion="L", omega_c=math.pi / 4.0)
    w = res["weights"]
    assert isinstance(w, torch.Tensor) and float(w[-1]) >= 1.0 - 1e-3
    assert abs(float(res["value"]) - 1.55103278403) / 1.55103278403 <= 1e-8
    assert float(res["efficiency_bound"]) >= 1.0 - 1e-6
    om_d = torch.tensor([math.acos((math.sqrt(153.0) - 5.0) / 8.0)], dtype=torch.float64)
    res_d = input_spectrum_design(b, f, omegas=om_d, sigma=1.0, criterion="L", omega_c=math.pi / 4.0)
    assert abs(float(res_d["value"]) - 1.68906945204) / 1.68906945204 <= 1e-10


def test_l_criterion_independent_optimality() -> None:
    gen = torch.Generator().manual_seed(3)
    b, f = torch.randn((2,), generator=gen, dtype=torch.float64), torch.tensor([-0.4], dtype=torch.float64)
    om = math.pi * (torch.arange(1, 49, dtype=torch.float64) - 0.5) / 48.0
    omega_c = float(0.2 + (math.pi - 0.4) * torch.rand((), generator=gen, dtype=torch.float64))
    sigma = 0.8
    res = input_spectrum_design(b, f, omegas=om, sigma=sigma, criterion="L", omega_c=omega_c)
    w = res["weights"]
    assert isinstance(w, torch.Tensor)
    theta = torch.cat([b, f])

    def _g_ri(om_t: torch.Tensor):
        def _fn(th: torch.Tensor) -> torch.Tensor:
            z1 = torch.exp((-1j) * om_t)
            g = (th[0] * z1 + th[1] * (z1 * z1)) / (1.0 + th[2] * z1)
            return torch.stack([g.real, g.imag], dim=1)
        return _fn

    jac = torch.autograd.functional.jacobian(_g_ri(om), theta)
    m_w = torch.einsum("m,mrp,mrq->pq", w, jac, jac) / (sigma * sigma)
    m_unif = torch.einsum("mrp,mrq->pq", jac, jac) / (om.shape[0] * sigma * sigma)
    L_ref = torch.autograd.functional.jacobian(_g_ri(torch.tensor([omega_c], dtype=torch.float64)), theta)[0].T
    y_ref = torch.linalg.solve(m_w, L_ref)
    f_ref = float((L_ref * y_ref).sum())
    d_ref = torch.einsum("mrp,pk,mrq,qk->m", jac, y_ref, jac, y_ref) / (sigma * sigma)
    eff_ref = f_ref / float(d_ref.max())
    assert eff_ref >= 1.0 - 1e-5 and abs(eff_ref - float(res["efficiency_bound"])) <= 1e-10
    assert float(res["value"]) <= float((L_ref * torch.linalg.solve(m_unif, L_ref)).sum())


def test_c_criterion() -> None:
    gen = torch.Generator().manual_seed(3)
    b, f = torch.randn((2,), generator=gen, dtype=torch.float64), torch.tensor([-0.4], dtype=torch.float64)
    om = math.pi * (torch.arange(1, 49, dtype=torch.float64) - 0.5) / 48.0
    omega_c = float(0.2 + (math.pi - 0.4) * torch.rand((), generator=gen, dtype=torch.float64))
    z1 = cmath.exp(-1j * omega_c)
    fv, bv = 1.0 + float(f[0]) * z1, float(b[0]) * z1 + float(b[1]) * (z1 * z1)
    c_col = torch.tensor([(z1 / fv).real, ((z1 * z1) / fv).real, (-z1 * bv / (fv * fv)).real], dtype=torch.float64)[:, None]
    res = input_spectrum_design(b, f, omegas=om, sigma=0.8, criterion="L", L=c_col, max_iter=20_000)
    assert float(res["efficiency_bound"]) >= 1.0 - 1e-3


def test_l_criterion_both_L_and_omega_c_raises() -> None:
    with pytest.raises(ValueError):
        input_spectrum_design(
            torch.tensor([1.0], dtype=torch.float64), torch.tensor([-0.5], dtype=torch.float64),
            criterion="L", L=torch.ones((2, 1), dtype=torch.float64), omega_c=math.pi / 4.0,
        )
