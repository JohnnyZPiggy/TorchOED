import math
import torch
from torchoed import maximin_certificate

F = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]], dtype=torch.float64)
w = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)


def test_maximin_certificate_single_scenario_d_oracle():
    result = maximin_certificate(F, w, "D")
    for key, exact in (("worst_efficiency_lower", math.sqrt(3.0) / 2.0), ("ratio_bound", 0.5)):
        assert math.isclose(result[key], exact, rel_tol=1e-7)
        assert result[key] <= exact + 1e-12


def test_maximin_certificate_single_scenario_a_oracle():
    result = maximin_certificate(F, w, "A")
    for key, exact in (("worst_efficiency_lower", (2.0 + math.sqrt(3.0)) / 4.0), ("ratio_bound", 0.5)):
        assert math.isclose(result[key], exact, rel_tol=1e-7)
        assert result[key] <= exact + 1e-12
