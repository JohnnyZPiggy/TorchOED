"""Tests for §315 assembly error and certified maximin D ratio (#2192)."""

from fractions import Fraction

import pytest
import torch

from torchoed import approximate_design, maximin_design
from torchoed.certificates.robust import _assemble_information_explicit, _maximin_ratio_certified_d


def _exact_m_and_h(X: torch.Tensor, w: torch.Tensor):
    m, p = X.shape
    wf = [Fraction(float(w[i])) for i in range(m)]
    Xf = [[Fraction(float(X[i, j])) for j in range(p)] for i in range(m)]
    M = [[Fraction(0) for _ in range(p)] for _ in range(p)]
    H = [[Fraction(0) for _ in range(p)] for _ in range(p)]
    for i in range(m):
        wi = wf[i]
        xi = Xf[i]
        for a in range(p):
            wa = wi * xi[a]
            for b in range(p):
                prod = wa * xi[b]
                M[a][b] += prod
                H[a][b] += abs(prod)
    return M, H


def _exp_decay_F(K: int, m: int) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)
    eb = torch.exp(-b[:, None] * x[None, :])
    return torch.stack((eb, -x[None, :] * eb), dim=-1)


def test_assembly_oracle_315():
    u = 2.0**-53
    for seed in range(10):
        m = 1000 if seed % 2 == 0 else 5000
        p = 2 if seed < 5 else 3
        g = torch.Generator().manual_seed(3150 + seed)
        X = torch.randn((m, p), generator=g, dtype=torch.float64)
        w = torch.rand(m, generator=g, dtype=torch.float64)
        w = w / w.sum()
        M_hat, H_hat, d = _assemble_information_explicit(X, w)
        assert torch.equal(M_hat, M_hat.mT)
        M_ex, H_ex = _exact_m_and_h(X, w)
        gd2 = (d + 2) * u / (1.0 - (d + 2) * u)
        err = torch.empty((p, p), dtype=torch.float64)
        for a in range(p):
            for b in range(p):
                da = abs(Fraction(float(M_hat[a, b])) - M_ex[a][b])
                assert float(da) <= gd2 * float(H_ex[a][b])
                err[a, b] = float(da)
        eps = gd2 * float(H_hat.norm()) / (1.0 - gd2) * (1.0 + 1e-12)
        assert float(torch.linalg.matrix_norm(err, ord=2)) <= eps


def test_ratio_oracle_mpmath_315():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    for seed in range(10):
        K, m, p = 3, 300, 2
        x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
        b = torch.linspace(1.0 + 0.1 * seed, 5.0 + 0.1 * seed, K, dtype=torch.float64)
        eb = torch.exp(-b[:, None] * x[None, :])
        F = torch.stack((eb, -x[None, :] * eb), dim=-1)
        loc = torch.tensor(
            [float(approximate_design(F[k], "D", tol=1e-12)["value"]) for k in range(K)],
            dtype=torch.float64,
        )
        bnds = torch.tensor(
            [float(approximate_design(F[k], "D", tol=1e-12)["efficiency_bound"]) for k in range(K)],
            dtype=torch.float64,
        )
        sol = maximin_design(F, "D", method="interior")
        w, lam = sol["weights"], sol["lam"]
        cert = _maximin_ratio_certified_d(F, w, lam, loc, bnds)
        n_ex = mp.inf
        d_sum = mp.mpf(0)
        Ms_mp = []
        for k in range(K):
            M_ex, _ = _exact_m_and_h(F[k], w)
            Mm = mp.matrix([[mp.mpf(M_ex[i][j].numerator) / mp.mpf(M_ex[i][j].denominator) for j in range(p)] for i in range(p)])
            Ms_mp.append(mp.inverse(Mm))
            vk = mp.log(mp.det(Mm)) - mp.mpf(float(loc[k]))
            n_ex = min(n_ex, vk / p + mp.log(mp.mpf(float(bnds[k]))))
            d_sum += mp.mpf(float(lam[k])) * vk / p
        g_ex = mp.mpf(0)
        for i in range(m):
            val = mp.mpf(0)
            for k in range(K):
                fk = [mp.mpf(float(F[k, i, j])) for j in range(p)]
                xki = sum(fk[a] * sum(Ms_mp[k][a, b] * fk[b] for b in range(p)) for a in range(p))
                val += mp.mpf(float(lam[k])) * xki
            g_ex = max(g_ex, val / p)
        exact_ratio = mp.exp(n_ex - (d_sum + mp.log(g_ex)))
        assert 0.0 < cert
        assert mp.mpf(cert) <= exact_ratio


def test_end_to_end_315():
    F = _exp_decay_F(3, 12_000)
    res = maximin_design(F, "D", method="interior", screen=True)
    assert "ratio_bound_certified" in res
    assert 0.0 < float(res["ratio_bound_certified"]) <= float(res["ratio_bound"])
    res_a = maximin_design(F, "A", method="interior", screen=True)
    assert "ratio_bound_certified" in res_a
    assert 0.0 < float(res_a["ratio_bound_certified"]) <= float(res_a["ratio_bound"])


def test_fail_closed_315():
    F = torch.tensor(
        [[[1.0, 0.0], [0.0, 1e-9], [1.0, 0.0]]],
        dtype=torch.float64,
    )
    w = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64)
    lam = torch.tensor([1.0], dtype=torch.float64)
    loc = torch.tensor([0.0], dtype=torch.float64)
    bnds = torch.tensor([1.0], dtype=torch.float64)
    assert _maximin_ratio_certified_d(F, w, lam, loc, bnds) == 0.0
