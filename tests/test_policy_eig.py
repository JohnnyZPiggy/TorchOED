"""Tests for policy_eig_bounds (P7 gate §196)."""
import math
import pytest
import torch

from torchoed.bayes import _spce_snmc_terms, policy_eig_bounds


def _prior_scalar(k: int, g: torch.Generator | None) -> torch.Tensor:
    return torch.randn(k, 1, dtype=torch.float64, generator=g)


def _sim_lg(theta: torch.Tensor, xi: torch.Tensor, g: torch.Generator | None) -> torch.Tensor:
    mean = (theta * xi).sum(dim=-1, keepdim=True)
    return mean + torch.randn(mean.shape, dtype=theta.dtype, generator=g)


def _ll_lg(y: torch.Tensor, theta: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    mean = (theta * xi[:, None, :]).sum(dim=-1)
    return -0.5 * (y[:, 0:1] - mean).square() - 0.5 * math.log(2.0 * math.pi)


def test_196c_oracles_and_monotonicity():
    non_adap = lambda xh, yh: torch.ones((xh.shape[0], 1), dtype=torch.float64)
    adap = lambda xh, yh: (torch.ones((xh.shape[0], 1), dtype=torch.float64) if yh.shape[1] == 0
                           else torch.where(yh[:, 0, :] >= 0.0, 1.0, 2.0))
    for policy, truth in ((non_adap, 0.5 * math.log(3.0)), (adap, 0.25 * math.log(18.0))):
        out = {}
        for L in (1, 10, 100):
            r = policy_eig_bounds(policy, _sim_lg, _ll_lg, _prior_scalar,
                                  T=2, L=L, n=20_000, generator=torch.Generator().manual_seed(196))
            assert r["spce"] - 4.0 * r["spce_se"] <= truth <= r["snmc"] + 4.0 * r["snmc_se"]
            out[L] = r
        assert out[100]["spce"] > out[1]["spce"]
        assert out[100]["snmc"] < out[1]["snmc"]


def test_per_term_bound_and_validation():
    non_adap = lambda xh, yh: torch.ones((xh.shape[0], 1), dtype=torch.float64)
    r = policy_eig_bounds(non_adap, _sim_lg, _ll_lg, _prior_scalar,
                          T=2, L=10, n=2000, generator=torch.Generator().manual_seed(7))
    assert r["spce"] <= math.log(11.0) + 1e-12
    log_p = torch.randn(2000, 11, dtype=torch.float64, generator=torch.Generator().manual_seed(8))
    z_pce, _ = _spce_snmc_terms(log_p)
    assert float(z_pce.max()) <= math.log(11.0) + 1e-12
    with pytest.raises(ValueError):
        policy_eig_bounds(non_adap, _sim_lg, _ll_lg, _prior_scalar, T=2, L=0, n=10)


def test_linear_gaussian_3step_2d():
    X = torch.tensor([[1.0, 0.0], [0.0, 1.5], [0.8, -0.6]], dtype=torch.float64)
    truth = 0.5 * float(torch.linalg.slogdet(torch.eye(3, dtype=torch.float64) + X @ X.T).logabsdet)
    policy = lambda xh, yh: X[xh.shape[1]].expand(xh.shape[0], 2)
    prior = lambda k, g: torch.randn(k, 2, dtype=torch.float64, generator=g)
    r = policy_eig_bounds(policy, _sim_lg, _ll_lg, prior,
                          T=3, L=100, n=20_000, generator=torch.Generator().manual_seed(1960))
    assert r["spce"] - 4.0 * r["spce_se"] <= truth <= r["snmc"] + 4.0 * r["snmc_se"]
