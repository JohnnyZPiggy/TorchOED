import math

import torch

from torchoed import approximate_design, weighted_information


def _quadratic_features():
    x = torch.linspace(-1, 1, 201, dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x.square()), 1)


def _assert_support(weights, support_indices, expected_weights, tol=1e-6):
    expected = torch.tensor(expected_weights, dtype=torch.float64)
    assert torch.allclose(weights[support_indices], expected, atol=tol, rtol=0)
    mask = torch.ones(len(weights), dtype=torch.bool)
    mask[support_indices] = False
    assert float(weights[mask].sum()) < tol


def test_quadratic_d_optimal_closed_form():
    F = _quadratic_features()
    result = approximate_design(F, "D", tol=1e-12)
    _assert_support(result["weights"], [0, 100, 200], [1 / 3, 1 / 3, 1 / 3])
    assert abs(float(result["value"]) - math.log(4 / 27)) <= 1e-6
    assert abs(math.exp(float(result["value"])) - 4 / 27) <= 1e-6
    M = weighted_information(F, result["weights"])
    sensitivity = (F @ torch.linalg.solve(M, F.mT)).diagonal()
    assert abs(float(sensitivity.max()) - 3.0) <= 1e-6
    assert result["efficiency_bound"] >= 1 - 1e-6


def test_quadratic_a_optimal_closed_form():
    F = _quadratic_features()
    result = approximate_design(F, "A", tol=1e-12)
    _assert_support(result["weights"], [0, 100, 200], [0.25, 0.5, 0.25])
    assert abs(-float(result["value"]) - 8.0) <= 1e-6
    assert result["efficiency_bound"] >= 1 - 1e-6


def test_quadratic_i_optimal_closed_form():
    F = _quadratic_features()
    W = torch.tensor(
        [[1.0, 0.0, 1 / 3], [0.0, 1 / 3, 0.0], [1 / 3, 0.0, 1 / 5]],
        dtype=torch.float64,
    )
    result = approximate_design(F, "I", B=W, tol=1e-12)
    _assert_support(result["weights"], [0, 100, 200], [0.25, 0.5, 0.25])
    assert abs(-float(result["value"]) - 32 / 15) <= 1e-6
    assert result["efficiency_bound"] >= 1 - 1e-6


def test_linear_d_optimal_closed_form():
    x = torch.linspace(-1, 1, 201, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x), 1)
    result = approximate_design(F, "D", tol=1e-12)
    _assert_support(result["weights"], [0, 200], [0.5, 0.5])
    assert abs(float(result["value"]) - 0.0) <= 1e-6
    assert abs(math.exp(float(result["value"])) - 1.0) <= 1e-6
    assert result["efficiency_bound"] >= 1 - 1e-6
