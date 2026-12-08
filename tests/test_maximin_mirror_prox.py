"""§180–§181 adaptive entropic mirror-prox tests for maximin_design."""
import pytest
import torch

from torchoed import maximin_certificate, maximin_design


def _mm_features() -> torch.Tensor:
    xs = torch.tensor([0.1, 0.5, 1.0], dtype=torch.float64)
    return torch.stack([
        torch.stack([xs / (b + xs), -xs / (b + xs) ** 2], dim=1)
        for b in (0.2, 1.0)
    ], dim=0)


def test_mirror_prox_mm_oracle():
    F = _mm_features()
    w_star = torch.tensor(
        [0.266741366956028302629657022120, 0.277131808041900749945305737804, 0.456126825002070947425037240076],
        dtype=torch.float64,
    )
    lam_star = torch.tensor(
        [0.423394947271347100958979418226, 0.576605052728652899041020581774],
        dtype=torch.float64,
    )
    R_star = 0.8627858954093777
    r = maximin_design(F, "D", method="mirror_prox", delta=0.5, tol=1e-8, max_iter=5000)
    assert r["reason"] == "certified"
    assert R_star - 1e-8 <= r["worst_efficiency_lower"] <= R_star + 1e-12
    assert float((r["weights"] - w_star).abs().max()) <= 1e-5
    assert float((r["lam"] - lam_star).abs().max()) <= 1e-4


def test_mirror_prox_consistency_and_weak_duality():
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        F = torch.randn(3, 6, 2, generator=g, dtype=torch.float64)
        mp = maximin_design(F, "D", method="mirror_prox", delta=0.05, tol=1e-6, max_iter=500)
        cert = maximin_certificate(F, mp["weights"], "D", lam=mp["lam"])
        assert abs(mp["ratio_bound"] - cert["ratio_bound"]) <= 1e-12
        fw = maximin_design(F, "D", tol=1e-4, max_iter=500)
        assert mp["worst_efficiency_lower"] <= fw["worst_efficiency_lower"] / fw["ratio_bound"] + 1e-9


def test_mirror_prox_validation():
    F = _mm_features()
    with pytest.raises(ValueError):
        maximin_design(F, "A", method="mirror_prox")
    with pytest.raises(ValueError):
        maximin_design(F, "D", method="mirror_prox", delta=0.0)
    with pytest.raises(ValueError):
        maximin_design(F, "D", method="unknown")
