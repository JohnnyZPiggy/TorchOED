"""Tests for box_maximin_design(..., master="interior") (#1889)."""
from __future__ import annotations

import math
import pytest
import torch

from torchoed import box_hessian_bounds
from torchoed.robust import box_maximin_design


def _mm_features(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    q = k[..., None] + x
    return torch.stack((x / q, -x / q.square()), dim=-1)


def _mm_rescore(x: torch.Tensor, w: torch.Tensor, ks: torch.Tensor) -> float:
    x, w = x[w > 0], w[w > 0]
    i, j = torch.triu_indices(x.numel(), x.numel(), 1)
    a, b = x[i], x[j]
    local = ks / (2 * ks + 1)
    det_local = (0.5 * local * (1 - local) / ((ks + local) * (ks + 1)).square()).square()
    cross = a * b * (b - a) / ((ks[:, None] + a) * (ks[:, None] + b)).square()
    return float(((cross.square() @ (w[i] * w[j])) / det_local).sqrt().min().item())


def test_box_maximin_interior_matches_fw_and_certifies():
    x = torch.linspace(0.01, 1.0, 101, dtype=torch.float64)
    lo, hi = torch.tensor([1.0, 1.0], dtype=torch.float64), torch.tensor([1.0, 10.0], dtype=torch.float64)
    kw = dict(
        whiten=True, eps=0.05,
        metric_hessian_bounds=lambda l, h, c: box_hessian_bounds("michaelis_menten", x, l, h, metric=c),
    )
    f_fn = lambda theta: _mm_features(x, theta[1])
    h_fn = lambda l, h: box_hessian_bounds("michaelis_menten", x, l, h)
    r_fw = box_maximin_design(f_fn, h_fn, lo, hi, master="frank_wolfe", max_boxes=8, tol=1e-2, **kw)
    r_int = box_maximin_design(f_fn, h_fn, lo, hi, master="interior", tol=1e-4, **kw)
    assert r_int["reason"] == "certified"
    assert max(r_fw["lower"], r_int["lower"]) <= min(r_fw["upper"], r_int["upper"]) + 1e-9
    ks = torch.logspace(0.0, 1.0, 10_000, dtype=torch.float64)
    assert r_int["lower"] <= math.log(_mm_rescore(x, r_int["weights"], ks)) + 1e-9
    assert r_fw["lower"] <= math.log(_mm_rescore(x, r_fw["weights"], ks)) + 1e-9


def test_box_maximin_interior_validation():
    x = torch.linspace(0.1, 1.0, 10, dtype=torch.float64)
    lo, hi = torch.tensor([1.0, 1.0], dtype=torch.float64), torch.tensor([1.0, 2.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="master"):
        box_maximin_design(lambda t: _mm_features(x, t[1]), lambda l, h: box_hessian_bounds("michaelis_menten", x, l, h), lo, hi, criterion="A", master="interior")
    with pytest.raises(ValueError, match="master"):
        box_maximin_design(lambda t: _mm_features(x, t[1]), lambda l, h: box_hessian_bounds("michaelis_menten", x, l, h), lo, hi, master="unknown")
