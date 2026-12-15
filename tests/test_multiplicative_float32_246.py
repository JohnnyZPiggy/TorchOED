import pytest
import torch

from torchoed import approximate_design


def features():
    return torch.randn(2000, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))


def test_default_gram_is_unchanged():
    F = features()
    default = approximate_design(F, method="multiplicative", tol=1e-8)
    explicit = approximate_design(F, method="multiplicative", tol=1e-8, gram="float64")
    assert torch.equal(default["weights"], explicit["weights"])
    assert all(default[key] == explicit[key] for key in ("value", "iterations", "efficiency_bound"))


def test_float32_finishes_with_float64_certificate():
    F = features()
    reference = approximate_design(F, method="multiplicative", tol=1e-12)
    result = approximate_design(F, method="multiplicative", tol=1e-8, gram="float32")
    assert result["efficiency_bound"] >= 1 - 1e-8
    assert abs(result["value"] - reference["value"]) <= 1e-7


def test_quadratic_design():
    x = torch.linspace(-1, 1, 5, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    result = approximate_design(F, method="multiplicative", gram="float32")
    torch.testing.assert_close(result["weights"], x.new_tensor([1/3, 0, 1/3, 0, 1/3]),
                               rtol=0, atol=1e-6)


def test_float32_requires_multiplicative():
    with pytest.raises(ValueError, match="requires multiplicative or away D"):
        approximate_design(features(), method="pairwise", gram="float32")
