"""Independent §210 closed-form checks for adaptive regret mirror-prox."""
import math

import pytest
import torch

from torchoed.solvers.regret import regret_robust_design


@pytest.mark.parametrize("objective", ["additive", "relative"])
def test_section_232_certificate(objective):
    x = torch.tensor([-1., -.5, 0., .5, 1.], dtype=torch.float64)
    scenarios = [torch.stack((torch.ones_like(x), x, x.square()), dim=1),
                 torch.stack((torch.ones_like(x), x), dim=1)]
    bounds = torch.tensor([[8., 8.], [2., 2.]], dtype=torch.float64)
    delta = 1e-8
    result = regret_robust_design(scenarios, objective=objective, opt_bounds=bounds, steps=2000, tol=0)
    if objective == "additive":
        oracle = 2 - math.sqrt(2)
        restriction = delta / (1 - delta) * (result["upper"] + 8)
    else:
        oracle = math.log((1 + math.sqrt(2)) / 2)
        restriction = -math.log1p(-delta)
    assert result["lower"] <= oracle <= result["upper"]
    assert result["gap"] <= 2e-3
    assert 0 < result["step_sum"] and math.isfinite(result["step_sum"])
    assert math.isfinite(result["rate_bound"]) and math.isfinite(result["halvings"])
    assert result["gap"] <= result["rate_bound"] + 2 * restriction + 1e-12
    print(objective, {key: result[key] for key in ("lower", "upper", "rate_bound", "halvings", "step_sum")})
    if objective == "additive":
        longer = regret_robust_design(scenarios, objective=objective, opt_bounds=bounds, steps=5000, tol=0)
        assert longer["iterations"] == 5000
        assert longer["gap"] <= result["gap"]
