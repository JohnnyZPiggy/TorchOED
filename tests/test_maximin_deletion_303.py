"""Tests for §303 maximin weight bounds and certified deletion loss gamma (#2133)."""
import pytest
import torch

from torchoed import maximin_design
from torchoed.certificates.robust import (
    _maximin_deletion_gamma,
    _maximin_evaluate,
    _maximin_weight_bounds,
)
from torchoed.information import weighted_information
from torchoed.solvers.maximin import _maximin_locals


def _seeded_instances():
    configs = [(2, 2, 101), (2, 3, 102), (3, 2, 103), (3, 3, 104), (2, 3, 105), (3, 2, 106)]
    out = []
    for K, p, seed in configs:
        g = torch.Generator().manual_seed(seed)
        out.append((K, p, seed, torch.randn((K, 40, p), generator=g, dtype=torch.float64)))
    return out


def _rel_eigmin(M_ref: torch.Tensor, M_cmp: torch.Tensor) -> float:
    ev, V = torch.linalg.eigh(0.5 * (M_ref + M_ref.T))
    inv_sqrt = (V * ev.rsqrt()) @ V.T
    S = inv_sqrt @ M_cmp @ inv_sqrt
    return float(torch.linalg.eigvalsh(0.5 * (S + S.T)).min())


def test_deletion_gamma_exact_algebra():
    eps = torch.tensor([0.2], dtype=torch.float64)
    d = torch.tensor([[2.0]], dtype=torch.float64)
    a = torch.tensor([1.0], dtype=torch.float64)
    gamma = _maximin_deletion_gamma(eps, d, a)
    assert abs(float(gamma) - 0.75) <= 1e-15

    eps_ge1 = torch.tensor([0.6, 0.5], dtype=torch.float64)
    d2 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    assert float(_maximin_deletion_gamma(eps_ge1, d2, a)) == 0.0


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_deletion_lemma_and_weight_bounds(criterion):
    m = 40
    unif = torch.full((m,), 1.0 / m, dtype=torch.float64)
    for idx, (K, p, _seed, F) in enumerate(_seeded_instances()):
        ref = maximin_design(F, criterion, method="interior", tol=1e-11)
        w_star = ref["weights"]
        w = 0.9 * w_star + 0.1 * unif

        M_w = [weighted_information(F[k], w) for k in range(K)]
        M_s = [weighted_information(F[k], w_star) for k in range(K)]
        a = torch.tensor([_rel_eigmin(M_w[k], M_s[k]) for k in range(K)], dtype=torch.float64)

        order = torch.argsort(w_star)
        R = order[:5]
        if idx % 2 == 1:
            supp = torch.nonzero(w_star > 1e-3).flatten()
            R = torch.cat([R, supp[:1]]).unique()

        d_R = torch.stack([
            (F[k, R] * (F[k, R] @ torch.cholesky_inverse(torch.linalg.cholesky(M_w[k])))).sum(1)
            for k in range(K)
        ])
        eps_R = w_star[R] + 1e-6
        gamma = float(_maximin_deletion_gamma(eps_R, d_R, a))
        if gamma > 0.0:
            v = w_star.clone()
            v[R] = 0.0
            v = v / v.sum()
            for k in range(K):
                M_v = weighted_information(F[k], v)
                assert _rel_eigmin(M_s[k], M_v) >= gamma - 1e-10

        # Test 3: weight-bound safety at tol=1e-3 design
        approx = maximin_design(F, criterion, method="interior", tol=1e-3)
        local, bounds = _maximin_locals(F, criterion, None, 1e-9, 100_000)
        sens, cert = _maximin_evaluate(F, approx["weights"], criterion, None, approx["lam"], local, bounds)
        eps = _maximin_weight_bounds(
            criterion, sens, cert["scenario_values"], local, bounds,
            approx["lam"], cert["ratio_bound"], p,
        )
        assert bool((w_star <= eps + 1e-8).all())
