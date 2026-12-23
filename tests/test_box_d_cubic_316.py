"""Tests for the §316 cubic-remainder D-box bound (#2205)."""

import pytest
import torch

from torchoed import approximate_design, box_affine_bound, box_maximin_design

_X = torch.arange(1, 401, dtype=torch.float64) / 400.0


def _mm_features(theta: torch.Tensor) -> torch.Tensor:
    s = theta[0] + _X
    return torch.stack((_X / s, -_X / s.square()), dim=-1)


def _mm_h_bounds(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    s = lo[0] + _X
    return torch.hypot(2.0 * _X / s.pow(3), 6.0 * _X / s.pow(4))


def _mm_h_center(theta: torch.Tensor) -> torch.Tensor:
    s = theta[0] + _X
    return torch.stack((2.0 * _X / s.pow(3), -6.0 * _X / s.pow(4)), dim=-1)[:, :, None, None]


def _mm_h_lip(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    s = lo[0] + _X
    return torch.hypot(6.0 * _X / s.pow(4), 24.0 * _X / s.pow(5))


def _mm_box_inputs(k: int):
    c = torch.tensor([0.55], dtype=torch.float64)
    hw = torch.tensor([0.45 / (2**k)], dtype=torch.float64)
    lo, hi = c - hw, c + hw
    F0 = _mm_features(c)
    J0 = torch.func.jacrev(_mm_features)(c)
    H = _mm_h_bounds(lo, hi)
    H0 = _mm_h_center(c)
    HL = _mm_h_lip(lo, hi)
    w = torch.zeros(400, dtype=torch.float64)
    w[104] = 0.5
    w[399] = 0.5
    return F0, J0, H, w, hw, H0, HL, lo, hi


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (4, -0.1307689669),
        (6, -0.001226814114),
        (8, -1.591477702e-5),
        (10, -2.414744635e-7),
    ],
)
def test_box_d_cubic_table_oracle(k: int, expected: float):
    F0, J0, H, w, hw, H0, HL, _, _ = _mm_box_inputs(k)
    res = box_affine_bound(F0, J0, H, w, hw, M0=None, hessians0=H0, hessian_lipschitz=HL)
    assert res["lower_cubic"] == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("k", [4, 6])
def test_box_d_cubic_validity(k: int):
    F0, J0, H, w, hw, H0, HL, lo, hi = _mm_box_inputs(k)
    base = box_affine_bound(F0, J0, H, w, hw, M0=None)
    cubic = box_affine_bound(F0, J0, H, w, hw, M0=None, hessians0=H0, hessian_lipschitz=HL)
    assert "lower_cubic" not in base
    assert cubic["lower"] >= cubic["lower_cubic"]
    assert cubic["lower"] >= base["lower"]

    min_true = float("inf")
    for b_val in torch.linspace(lo.item(), hi.item(), 41, dtype=torch.float64):
        F = _mm_features(b_val.unsqueeze(0))
        M = F.T @ (w[:, None] * F)
        logdet_w = float(torch.linalg.slogdet(M).logabsdet)
        logdet_star = float(approximate_design(F, "D", tol=1e-12)["value"])
        min_true = min(min_true, (logdet_w - logdet_star) / F.shape[1])
    assert cubic["lower"] <= min_true


def test_box_d_cubic_fewer_boxes():
    lo = torch.tensor([0.1], dtype=torch.float64)
    hi = torch.tensor([1.0], dtype=torch.float64)
    eps = 0.1
    base = box_maximin_design(
        _mm_features, _mm_h_bounds, lo, hi, criterion="D", whiten=True, eps=eps, tol=1e-4, master="interior",
    )
    cubic = box_maximin_design(
        _mm_features, _mm_h_bounds, lo, hi, criterion="D", whiten=True, eps=eps, tol=1e-4, master="interior",
        hessians_center=_mm_h_center, hessian_lipschitz=_mm_h_lip,
    )
    assert base["reason"] == "certified"
    assert cubic["reason"] == "certified"
    assert int(base["boxes"]) >= 8
    assert int(cubic["boxes"]) < int(base["boxes"])


def test_box_d_cubic_arg_errors():
    F0, J0, H, w, hw, H0, HL, _, _ = _mm_box_inputs(6)
    with pytest.raises(ValueError, match="both"):
        box_affine_bound(F0, J0, H, w, hw, hessians0=H0)
    with pytest.raises(ValueError, match="both"):
        box_affine_bound(F0, J0, H, w, hw, hessian_lipschitz=HL)
