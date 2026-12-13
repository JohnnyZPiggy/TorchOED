"""Independent float64 reference checks for the §246 bounds."""

import torch

from torchoed.certificates.finite import _mixed_precision_certificate
from torchoed.operators.information import _gram_float32


def test_mixed_precision_bounds():
    rng = torch.Generator().manual_seed(246)
    for i in range(50):
        m = int(torch.randint(100, 20_001, (), generator=rng))
        p = int(torch.randint(2, 11, (), generator=rng))
        F = torch.randn((m, p), generator=rng, dtype=torch.float64)
        F *= torch.randn(p, dtype=F.dtype, generator=rng).exp()
        w = torch.rand(m, dtype=F.dtype, generator=rng)
        w[torch.randperm(m, generator=rng)[:m // 5]] = 1e-8
        w /= w.sum()
        M = F.mT @ (w[:, None] * F)
        B = F.abs().mT @ (w[:, None] * F.abs())
        H, c = _gram_float32(F, w, (16, 256, 4096)[i % 3])
        result = _mixed_precision_certificate(F, H, c)
        L = torch.linalg.cholesky(H)
        left = torch.linalg.solve_triangular(L, H - M, upper=False)
        relative = torch.linalg.solve_triangular(L, left.mT, upper=False).mT
        solved = torch.linalg.solve(M, F.mT)
        d_bound = p / (F.mT * solved).sum(0).max()
        a_bound = torch.linalg.inv(M).trace() / solved.square().sum(0).max()
        logdet = torch.linalg.slogdet(M).logabsdet
        assert ((H - M).abs() <= c * B).all()
        assert result["eta_bar"] >= torch.linalg.matrix_norm(relative, ord=2)
        assert result["d_efficiency_bound"] <= d_bound + 1e-12
        assert result["a_efficiency_bound"] <= a_bound + 1e-12
        assert result["logdet_lower"] <= logdet <= result["logdet_upper"]


def test_quadratic_d_bound():
    x = torch.linspace(-1, 1, 5, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    w = x.new_tensor([1 / 3, 0, 1 / 3, 0, 1 / 3])
    H, c = _gram_float32(F, w)
    assert _mixed_precision_certificate(F, H, c)["d_efficiency_bound"] >= 1 - 1e-5
