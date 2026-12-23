from fractions import Fraction

import torch

from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_ratio_certified_a


def _frac_inv(M: list[list[Fraction]]) -> list[list[Fraction]]:
    p = len(M)
    aug = [row[:] + [Fraction(int(i == j)) for j in range(p)] for i, row in enumerate(M)]
    for col in range(p):
        piv = next(r for r in range(col, p) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        aug[col] = [v / d for v in aug[col]]
        for r in range(p):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * p)]
    return [row[p:] for row in aug]


def _exact_ratio_a(
    F: torch.Tensor, w: torch.Tensor, lam: torch.Tensor,
    local: torch.Tensor, bounds: torch.Tensor,
) -> Fraction:
    K, m, p = F.shape
    wf = [Fraction(float(v)) for v in w.tolist()]
    lf = [Fraction(float(v)) for v in lam.tolist()]
    af = [Fraction(float(v)) for v in local.tolist()]
    bf = [Fraction(float(v)) for v in bounds.tolist()]
    c_lo = Fraction(0)
    t_hi = Fraction(0)
    s_vec = [Fraction(0) for _ in range(m)]
    for k in range(K):
        Fk = [[Fraction(float(v)) for v in row] for row in F[k].tolist()]
        M = [[sum(wf[i] * Fk[i][r] * Fk[i][c] for i in range(m)) for c in range(p)] for r in range(p)]
        H = _frac_inv(M)
        tr = sum(H[j][j] for j in range(p))
        c_lo += lf[k] * tr / af[k]
        t_hi = max(t_hi, tr / (bf[k] * af[k]))
        for i in range(m):
            r = [sum(H[a][b] * Fk[i][b] for b in range(p)) for a in range(p)]
            s_vec[i] += lf[k] * sum(x * x for x in r) / af[k]
    return (c_lo * c_lo) / (max(s_vec) * t_hi)


def test_section_317e_exact_oracle():
    F = torch.tensor([[[2.0], [1.0]], [[1.0], [2.0]]], dtype=torch.float64)
    w = torch.tensor([0.25, 0.75], dtype=torch.float64)
    lam = torch.tensor([0.5, 0.5], dtype=torch.float64)
    local = torch.tensor([0.25, 0.25], dtype=torch.float64)
    bounds = torch.tensor([1.0, 1.0], dtype=torch.float64)
    got = _maximin_ratio_certified_a(F, w, lam, local, bounds)
    exact = 14.0 / 29.0
    assert exact * (1.0 - 1e-9) <= got <= exact


def test_random_instances_against_fraction_oracle():
    gen = torch.Generator().manual_seed(3170)
    for idx in range(30):
        K = 2 if idx % 2 == 0 else 3
        p = 2 if (idx // 2) % 2 == 0 else 3
        m = 50
        F = torch.randn((K, m, p), generator=gen, dtype=torch.float64)
        w = torch.rand(m, generator=gen, dtype=torch.float64)
        w = w / w.sum()
        lam = torch.rand(K, generator=gen, dtype=torch.float64)
        lam = lam / lam.sum()
        M = torch.einsum("kmi,m,kmj->kij", F, w, F)
        tr = torch.diagonal(torch.linalg.inv(M), dim1=-2, dim2=-1).sum(-1)
        local = tr * (1.0 + 1e-3)
        bounds = torch.full((K,), 0.99, dtype=torch.float64)
        got = _maximin_ratio_certified_a(F, w, lam, local, bounds)
        exact = float(_exact_ratio_a(F, w, lam, local, bounds))
        assert got <= exact
        assert got >= exact * (1.0 - 1e-6)


def test_singular_fails_closed():
    F = torch.zeros((2, 4, 2), dtype=torch.float64)
    w = torch.full((4,), 0.25, dtype=torch.float64)
    lam = torch.tensor([0.5, 0.5], dtype=torch.float64)
    local = torch.tensor([1.0, 1.0], dtype=torch.float64)
    bounds = torch.tensor([1.0, 1.0], dtype=torch.float64)
    assert _maximin_ratio_certified_a(F, w, lam, local, bounds) == 0.0


def test_end_to_end_decay_instance():
    x = torch.linspace(0.0, 1.0, 2001, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, 4, dtype=torch.float64)
    e = torch.exp(-b[:, None] * x[None, :])
    F = torch.stack((e, -x[None, :] * e), dim=-1)
    res = maximin_design(F, "A", method="interior")
    val = res["ratio_bound_certified"]
    assert 0.0 < val <= res["ratio_bound"]
