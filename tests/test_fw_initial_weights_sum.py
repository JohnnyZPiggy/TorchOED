"""Tests for Frank-Wolfe warm-start and returned weight normalisation (#2254)."""
import pytest
import torch

from torchoed import approximate_design, weighted_information
from torchoed.solvers import frank_wolfe as fw


def _fixture():
    return torch.randn(3000, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)


@pytest.mark.parametrize("criterion", ("D", "A", "I"))
@pytest.mark.parametrize("method", ("pairwise", "away"))
def test_unnormalised_warm_start_returns_unit_sum_weights(criterion, method):
    F = _fixture()
    w0 = torch.full((3000,), 1 / 3000, dtype=torch.float64) * (1 + 5e-13)
    B = torch.eye(3, dtype=torch.float64) if criterion == "I" else None
    r = approximate_design(F, criterion, B=B, method=method, max_iter=50, initial_weights=w0)
    w = r["weights"]
    weighted_information(F, w)
    assert abs(float(w.sum()) - 1.0) <= 16 * torch.finfo(F.dtype).eps


def test_normalised_warm_start_is_bit_identical(monkeypatch):
    F = _fixture()
    w1 = approximate_design(F, "A", method="pairwise", max_iter=50)["weights"]
    assert abs(float(w1.sum()) - 1.0) <= 16 * torch.finfo(F.dtype).eps
    assert torch.equal(fw._init_fw_weights(F, w1), w1)

    new_w = approximate_design(F, "A", method="pairwise", max_iter=50, initial_weights=w1)["weights"]
    monkeypatch.setattr(fw, "_init_fw_weights", lambda _F, iw: iw.clone())
    old_w = approximate_design(F, "A", method="pairwise", max_iter=50, initial_weights=w1)["weights"]
    assert torch.equal(new_w, old_w)
