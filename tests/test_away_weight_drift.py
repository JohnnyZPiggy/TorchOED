"""Regression test for weight-sum drift in away-step Frank–Wolfe (#2146)."""

import torch

from torchoed import approximate_design, weighted_information


def test_away_screen_a_weight_sum_and_certificate():
    x = torch.linspace(0.0, 1.0, 2001, dtype=torch.float64)
    e = torch.exp(-5.0 * x)
    F = torch.stack((e, -x * e), dim=-1)
    tol = 1e-6
    res = approximate_design(F, "A", method="away", screen_every=10, tol=tol, max_iter=20400)
    w = res["weights"]
    eps = torch.finfo(torch.float64).eps
    assert abs(float(w.sum()) - 1.0) <= 64 * eps
    assert abs(float(w.sum()) - 1.0) <= 16 * eps
    weighted_information(F, w)
    fresh = approximate_design(F, "A", tol=tol, max_iter=0, initial_weights=w)
    assert abs(res["efficiency_bound"] - fresh["efficiency_bound"]) <= 1e-12
