"""Tests for §340 (e) sandwich_front_bound (docs/P15_GATE.md §340, §343)."""

from fractions import Fraction

import pytest
import torch

from torchoed.solvers.compound import sandwich_front_bound


def _three_point_oracle(t: float) -> tuple[float, torch.Tensor]:
    pts = [(0.0, 1.0), (0.5, 0.75), (1.0, 0.0)]
    best_v, best_p = -float("inf"), pts[0]
    for p in pts:
        v = t * p[0] + (1.0 - t) * p[1]
        if v > best_v:
            best_v, best_p = v, p
    return best_v, torch.tensor(best_p, dtype=torch.float64)


def test_t1_exact_three_point_front():
    # Closed-form Fraction delta for {A=(0,1), B=(1/2,3/4), C=(1,0)}: max(1/6, 3/10) = 3/10
    expected_delta = float(max(Fraction(1, 6), Fraction(3, 10)))

    # A1 witness: max_queries=4 reaches exact floor 3/10 while gap is still 1/12
    res4 = sandwich_front_bound(_three_point_oracle, max_queries=4, tol=0.0)
    assert res4["queries"] == 4
    assert torch.allclose(
        res4["lambdas"],
        torch.tensor([0.0, 0.5, 0.6, 1.0], dtype=torch.float64),
        atol=1e-15,
        rtol=0.0,
    )
    assert abs(res4["delta"] - expected_delta) <= 1e-12
    assert abs(res4["gap"] - float(Fraction(1, 12))) <= 1e-12

    # Full run: Q = 5 = 2V - 1, gap = 0.0, delta = 3/10
    res5 = sandwich_front_bound(_three_point_oracle, max_queries=16, tol=0.0)
    assert res5["queries"] == 5
    assert torch.allclose(
        res5["lambdas"],
        torch.tensor([0.0, 1.0 / 3.0, 0.5, 0.6, 1.0], dtype=torch.float64),
        atol=1e-15,
        rtol=0.0,
    )
    assert res5["gap"] == 0.0
    assert abs(res5["delta"] - expected_delta) <= 1e-12


def test_t2_quarter_circle_and_inconsistent_oracle():
    def _qc_oracle(offset: float):
        def _fn(t: float) -> tuple[float, torch.Tensor]:
            h = float((t * t + (1.0 - t) * (1.0 - t)) ** 0.5)
            return h + offset, torch.tensor([t / h, (1.0 - t) / h], dtype=torch.float64)
        return _fn

    t_grid = torch.linspace(0.0, 1.0, 10_001, dtype=torch.float64)
    h_grid = torch.sqrt(t_grid * t_grid + (1.0 - t_grid) * (1.0 - t_grid))

    def _dense_max_err(res: dict) -> float:
        lams, ups = res["lambdas"], res["uppers"]
        idx = torch.searchsorted(lams, t_grid, right=True).clamp(1, len(lams) - 1)
        a, b = lams[idx - 1], lams[idx]
        ua, ub = ups[idx - 1], ups[idx]
        hu = ua + (ub - ua) * (t_grid - a) / (b - a)
        return float((hu - h_grid).max().item())

    gaps_exact = {}
    for q in (8, 32):
        res_ex = sandwich_front_bound(_qc_oracle(0.0), max_queries=q, tol=0.0)
        assert res_ex["queries"] == q
        assert res_ex["gap"] >= _dense_max_err(res_ex) - 1e-12
        gaps_exact[q] = res_ex["gap"]

        res_in = sandwich_front_bound(_qc_oracle(0.01), max_queries=q, tol=0.0)
        assert res_in["queries"] == q
        assert res_in["gap"] >= _dense_max_err(res_in) - 1e-12
        assert res_in["gap"] >= 0.01 - 1e-12

    assert gaps_exact[32] < gaps_exact[8] / 4.0

    with pytest.raises(ValueError):
        sandwich_front_bound(lambda t: (0.0, torch.tensor([1.0, 1.0], dtype=torch.float64)))
