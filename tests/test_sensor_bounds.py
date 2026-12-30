"""§198 (b)-(e) matrix-free Lanczos/CG sensor-placement bound tests."""
import math
import pytest
import torch

from torchoed.solvers.sensor import (
    _lanczos_logdet_quad,
    _psi_and_grad,
    sensor_gap_bound,
    sensor_logdet_bounds,
    sensor_placement,
)


def _oracle_U() -> torch.Tensor:
    return torch.tensor([[1.0, 0.0, 0.0, 1.0],
                         [0.0, 1.0, 0.0, 1.0],
                         [0.0, 0.0, 1.0, 1.0]], dtype=torch.float64)


def _rand_instance(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, float]:
    g = torch.Generator().manual_seed(seed)
    n, m, k = 200, 30, 5
    U = torch.randn((n, m), generator=g, dtype=torch.float64) / math.sqrt(n)
    w = torch.rand((m,), generator=g, dtype=torch.float64)
    w = (w / w.sum() * k).clamp(max=1.0)
    w = w * (k / w.sum())
    return U, w, math.sqrt(0.5)


def test_exact_oracle_198e():
    U = _oracle_U()
    w_half = torch.full((4,), 0.5, dtype=torch.float64)
    res_half = sensor_gap_bound(U, w_half, 2, sigma=1.0)
    assert math.isclose(res_half["gap"], 2.0 / 9.0, abs_tol=1e-8)
    assert res_half["gap"] >= math.log(832.0 / 729.0)
    w_star = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0], dtype=torch.float64)
    assert sensor_gap_bound(U, w_star, 2, sigma=1.0)["gap"] <= 1e-8
    B = torch.eye(3, dtype=torch.float64) + U @ torch.diag(w_half) @ U.T
    ev, V = torch.linalg.eigh(B)
    logB = (V * torch.log(ev).unsqueeze(0)) @ V.T
    Z = torch.randint(0, 2, (3, 12), generator=torch.Generator().manual_seed(7), dtype=torch.int8).to(torch.float64) * 2.0 - 1.0
    Lam = float((w_half * U.square().sum(dim=0)).sum())
    lo, hi = _lanczos_logdet_quad(U, w_half, 1.0, Z, 3, Lam)
    exact = (Z * (logB @ Z)).sum(dim=0)
    torch.testing.assert_close(lo, exact, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(hi, exact, rtol=0.0, atol=1e-12)


def test_quadrature_signs_and_error_198b():
    U, w, sigma = _rand_instance(0)
    inv_s2 = 1.0 / (sigma * sigma)
    B = torch.eye(U.shape[0], dtype=torch.float64) + inv_s2 * (U * w.unsqueeze(0)) @ U.T
    ev, V = torch.linalg.eigh(B)
    logB = (V * torch.log(ev).unsqueeze(0)) @ V.T
    Z = torch.randint(0, 2, (U.shape[0], 20), generator=torch.Generator().manual_seed(1), dtype=torch.int8).to(torch.float64) * 2.0 - 1.0
    exact = (Z * (logB @ Z)).sum(dim=0)
    znorm2 = Z.square().sum(dim=0)
    Lam = float(inv_s2 * (w * U.square().sum(dim=0)).sum())
    q = Lam / (Lam + 2.0)
    for j in range(1, 7):
        lo, hi = _lanczos_logdet_quad(U, w, inv_s2, Z, j, Lam)
        assert bool((lo <= exact + 1e-10).all())
        assert bool((exact <= hi + 1e-10).all())
        e_gauss = (q ** (2 * j)) / ((2 * j) * (1.0 - q))
        e_radau = (q ** (2 * j - 1)) / ((2 * j - 1) * (1.0 - q))
        assert bool(((hi - exact) <= 2.0 * znorm2 * e_gauss + 1e-10).all())
        assert bool(((exact - lo) <= 2.0 * znorm2 * e_radau + 1e-10).all())


def test_trace_bracket_and_gap_validity():
    U, w, sigma = _rand_instance(0)
    inv_s2 = 1.0 / (sigma * sigma)
    B = torch.eye(U.shape[0], dtype=torch.float64) + inv_s2 * (U * w.unsqueeze(0)) @ U.T
    exact_psi = float(torch.linalg.slogdet(B).logabsdet)
    tb = sensor_logdet_bounds(U, w, sigma=sigma, probes=4000, lanczos_steps=8, eta=0.1,
                              generator=torch.Generator().manual_seed(42))
    assert tb["lower"] <= exact_psi <= tb["upper"]
    K = U.T @ U
    opt = sensor_placement(K, 5, sigma=sigma, tol=1e-10)
    psi_star = float(opt["value"]) + float(opt["gap"])
    psi_w, g_exact = _psi_and_grad(K, w, inv_s2)
    fw_exact = float(g_exact.topk(5).values.sum() - (g_exact * w).sum())
    for cg_tol in (1e-2, 1e-10):
        gb = sensor_gap_bound(U, w, 5, sigma=sigma, cg_tol=cg_tol)
        assert gb["gap"] >= psi_star - psi_w - 1e-10
        if cg_tol == 1e-10:
            assert math.isclose(gb["gap"], fw_exact, abs_tol=1e-7)


def test_validation():
    U = _oracle_U()
    w = torch.full((4,), 0.5, dtype=torch.float64)
    with pytest.raises(ValueError):
        sensor_logdet_bounds(U, w, eta=1.0)


def test_gap_bound_quadratic_intersection_198de():
    from fractions import Fraction

    U_int = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]
    w_f = [Fraction(1, 2)] * 4
    B = [[Fraction(int(a == b)) + sum(w_f[j] * U_int[a][j] * U_int[b][j] for j in range(4)) for b in range(3)] for a in range(3)]
    exp_lo, exp_hi, res_lo, res_hi = [], [], [], []
    for i in range(4):
        u = [Fraction(U_int[a][i]) for a in range(3)]
        Bu = [sum(B[a][b] * u[b] for b in range(3)) for a in range(3)]
        u2 = sum(v * v for v in u)
        alpha = u2 / sum(u[a] * Bu[a] for a in range(3))
        x = [alpha * v for v in u]
        Bx = [alpha * v for v in Bu]
        r = [u[a] - Bx[a] for a in range(3)]
        ux = sum(u[a] * x[a] for a in range(3))
        q = 2 * ux - sum(x[a] * Bx[a] for a in range(3))
        r2 = sum(v * v for v in r)
        cap = float(u2)
        lr = min(max(float(ux) - math.sqrt(cap) * math.sqrt(float(r2)), 0.0), cap)
        hr = min(max(float(ux) + math.sqrt(cap) * math.sqrt(float(r2)), 0.0), cap)
        res_lo.append(lr)
        res_hi.append(hr)
        exp_lo.append(min(max(max(lr, float(q)), 0.0), cap))
        exp_hi.append(min(max(min(hr, float(q + r2)), 0.0), cap))
    res = sensor_gap_bound(_oracle_U(), torch.full((4,), 0.5, dtype=torch.float64), 2, sigma=1.0, cg_max_iter=1)
    torch.testing.assert_close(res["grad_lower"], torch.tensor(exp_lo, dtype=torch.float64), rtol=0.0, atol=1e-12)
    torch.testing.assert_close(res["grad_upper"], torch.tensor(exp_hi, dtype=torch.float64), rtol=0.0, atol=1e-12)
    exact_g = torch.tensor([5.0 / 9.0, 5.0 / 9.0, 5.0 / 9.0, 1.0], dtype=torch.float64)
    assert bool(((res["grad_lower"] <= exact_g + 1e-12) & (exact_g <= res["grad_upper"] + 1e-12)).all())
    gap_res = sum(sorted(res_hi, reverse=True)[:2]) - 0.5 * sum(res_lo)
    assert res["gap"] >= math.log(832.0 / 729.0)
    assert res["gap"] <= gap_res + 1e-12
