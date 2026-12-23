import math

import pytest
import torch

from torchoed.approximate import approximate_design
from torchoed.certificates.robust import box_a_bound


def _mm_setup(c: float = 0.55):
    x = torch.arange(1, 401, dtype=torch.float64) / 400.0
    s = c + x
    F0 = torch.stack((x / s, -x / s.square()), dim=-1)
    J0 = torch.stack((-x / s.square(), 2.0 * x / s.pow(3)), dim=-1).unsqueeze(-1)
    H0 = torch.stack((2.0 * x / s.pow(3), -6.0 * x / s.pow(4)), dim=-1)[:, :, None, None]
    w = approximate_design(F0, "A", tol=1e-12)["weights"]
    assert isinstance(w, torch.Tensor)
    return x, F0, J0, H0, w


def _mm_bounds(x: torch.Tensor, b_lo: float):
    s = b_lo + x
    H = torch.hypot(2.0 * x / s.pow(3), 6.0 * x / s.pow(4))
    L = torch.hypot(6.0 * x / s.pow(4), 24.0 * x / s.pow(5))
    return H, L


def test_box_a_bound_313_oracle_table() -> None:
    c = 0.55
    x, F0, J0, H0, w = _mm_setup(c)
    expected = {
        6: (-0.00583552, -7.18603e-5),
        8: (-0.000162387, -1.30166e-6),
        10: (-7.66532e-6, -8.10764e-8),
    }
    for k, (exp_bound, true_inf) in expected.items():
        R = 0.45 / (2**k)
        H, L = _mm_bounds(x, c - R)
        out = box_a_bound(
            F0, J0, H, w, torch.tensor([R], dtype=torch.float64),
            second_order=True, tangent_dual=True, hessians0=H0, hessian_lipschitz=L,
        )
        assert out["l_a_cubic"] == pytest.approx(exp_bound, rel=1e-5)
        assert out["l_a_cubic"] <= true_inf


def test_box_a_bound_313_improvement_k8() -> None:
    c = 0.55
    x, F0, J0, H0, w = _mm_setup(c)
    R = 0.45 / (2**8)
    H, L = _mm_bounds(x, c - R)
    out = box_a_bound(
        F0, J0, H, w, torch.tensor([R], dtype=torch.float64),
        second_order=True, tangent_dual=True, hessians0=H0, hessian_lipschitz=L,
    )
    assert out["l_a_cubic"] > out["l_a_tangent"]
    assert out["l_a"] == out["l_a_cubic"]


def test_box_a_bound_313_fail_closed_k0() -> None:
    c = 0.55
    x, F0, J0, H0, w = _mm_setup(c)
    R = 0.45
    H, L = _mm_bounds(x, c - R)
    hw = torch.tensor([R], dtype=torch.float64)
    base = box_a_bound(F0, J0, H, w, hw, second_order=True, tangent_dual=True)
    out = box_a_bound(
        F0, J0, H, w, hw,
        second_order=True, tangent_dual=True, hessians0=H0, hessian_lipschitz=L,
    )
    assert "l_a_cubic" not in base
    assert math.isinf(out["l_a_cubic"]) and out["l_a_cubic"] < 0.0
    assert out["l_a"] == base["l_a"]
