"""Independent checks for the W73 shared operator extraction."""

import pytest
import torch

from torchoed.operators.information import _gram
from torchoed.operators.projections import _project_simplex
from torchoed.operators.spectral import _cholesky_logdet


def _host_indexed_simplex(a):
    u = torch.sort(a, descending=True).values
    cssv = torch.cumsum(u, dim=0) - 1.0
    k = torch.arange(1, a.numel() + 1, dtype=a.dtype, device=a.device)
    rho = int((u * k > cssv).nonzero()[-1].item())
    return (a - cssv[rho] / (rho + 1)).clamp(min=0.0)


def test_simplex_threshold_matches_host_indexed():
    rng = torch.Generator().manual_seed(730)
    lengths = torch.randint(1, 201, (1100,), generator=rng).tolist()
    differences = 0
    worst = 0.0
    for index, length in enumerate(lengths):
        values = 3 * torch.randn(length, dtype=torch.float64, generator=rng)
        if 1000 <= index < 1050:
            values = values.round()
        elif index >= 1050:
            values[0] = values.max() + 10
        expected = _host_indexed_simplex(values)
        result = _project_simplex(values)
        if not torch.equal(expected, result):
            differences += 1
            delta = (result - expected).abs()
            worst = max(worst, float(delta.max()))
            ulp = torch.nextafter(expected, torch.full_like(expected, float("inf"))) - expected
            assert (delta <= 4 * ulp).all()
        assert (result >= 0).all()
        assert abs(float(result.sum()) - 1) <= 1e-12
    print(f"projection differences={differences}/1100 max_abs={worst:.17g}")


@pytest.mark.parametrize("batch", [(), (3,)])
def test_weighted_gram_identity(batch):
    rng = torch.Generator().manual_seed(731)
    F = torch.randn((*batch, 17, 4), dtype=torch.float64, generator=rng)
    w = torch.rand((*batch, 17), dtype=F.dtype, generator=rng)
    expected = torch.einsum("...mi,...m,...mj->...ij", F, w, F)
    torch.testing.assert_close(_gram(F, w), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("batch", [(), (3,)])
def test_cholesky_logdet_identity(batch):
    rng = torch.Generator().manual_seed(732)
    X = torch.randn((*batch, 6, 4), dtype=torch.float64, generator=rng)
    M = X.mT @ X + torch.eye(4, dtype=X.dtype)
    expected = torch.linalg.slogdet(M).logabsdet
    torch.testing.assert_close(_cholesky_logdet(torch.linalg.cholesky(M)), expected, rtol=1e-12, atol=0)
