"""Tests for wiring the §313 cubic A-box bound into box_maximin_design (#2193)."""

import pytest
import torch

from torchoed import approximate_design, box_maximin_design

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


def test_box_maximin_cubic_fewer_boxes_and_validity():
    lo = torch.tensor([0.1], dtype=torch.float64)
    hi = torch.tensor([1.0], dtype=torch.float64)
    eps = 0.1
    base = box_maximin_design(
        _mm_features, _mm_h_bounds, lo, hi, criterion="A", whiten=True,
        eps=eps, tol=1e-4, master="interior",
    )
    cubic = box_maximin_design(
        _mm_features, _mm_h_bounds, lo, hi, criterion="A", whiten=True,
        eps=eps, tol=1e-4, master="interior",
        hessians_center=_mm_h_center, hessian_lipschitz=_mm_h_lip,
    )
    assert base["reason"] == "certified"
    assert cubic["reason"] == "certified"
    assert int(base["boxes"]) >= 8
    assert int(cubic["boxes"]) < int(base["boxes"])
    assert float(cubic["lower"]) <= float(cubic["upper"])

    w = cubic["weights"]
    assert isinstance(w, torch.Tensor)
    min_true = float("inf")
    for b_val in torch.linspace(0.1, 1.0, 41, dtype=torch.float64):
        F = _mm_features(b_val.unsqueeze(0))
        M = F.mT @ (w[:, None] * F)
        phi_w = float(torch.linalg.inv(M).trace())
        phi_star = float(-approximate_design(F, "A", tol=1e-12)["value"])
        log_eff = float(torch.log(torch.tensor(phi_star / phi_w, dtype=torch.float64)))
        min_true = min(min_true, log_eff)
    assert float(cubic["lower"]) <= min_true


def test_box_maximin_cubic_arg_errors():
    lo = torch.tensor([0.1], dtype=torch.float64)
    hi = torch.tensor([1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="both"):
        box_maximin_design(
            _mm_features, _mm_h_bounds, lo, hi, criterion="A", whiten=True,
            hessians_center=_mm_h_center,
        )
    with pytest.raises(ValueError, match="both"):
        box_maximin_design(
            _mm_features, _mm_h_bounds, lo, hi, criterion="A", whiten=True,
            hessian_lipschitz=_mm_h_lip,
        )
    with pytest.raises(ValueError, match="criterion='A'"):
        box_maximin_design(
            _mm_features, _mm_h_bounds, lo, hi, criterion="D", whiten=True,
            hessians_center=_mm_h_center, hessian_lipschitz=_mm_h_lip,
        )
