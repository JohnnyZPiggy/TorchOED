import torch

from torchoed.operators.information import _sensitivities_f32_apriori


def test_intervals():
    generator = torch.Generator().manual_seed(250)
    for i in range(30):
        p = (2, 10, 30)[i % 3]
        m = 200 + 60*i
        F = torch.randn(m, p, generator=generator, dtype=torch.float64)
        F *= 10**torch.linspace(0, 3, p, dtype=F.dtype)
        w = torch.rand(m, generator=generator, dtype=F.dtype)
        w /= w.sum()
        M = F.mT @ (w[:, None]*F)
        d = (F*torch.linalg.solve(M, F.mT).mT).sum(1)
        result = _sensitivities_f32_apriori(F, M)
        assert ((result["lower"] <= d) & (d <= result["upper"])).all()


def test_row_scaling():
    F = torch.randn(2000, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(253))
    widths = []
    for rows in (F, F*10**torch.linspace(0, 3, 10, dtype=F.dtype)):
        result = _sensitivities_f32_apriori(rows, rows.mT@rows/len(rows))
        widths.append(((result["upper"]-result["lower"])/result["d"]).max())
    assert max(widths) <= 2*min(widths)


def test_decisions():
    F = torch.randn(10_000, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    M = F.mT@F/len(F)
    d = (F*torch.linalg.solve(M, F.mT).mT).sum(1)
    U = d.max().clamp_min(10)
    epsilon = U-10
    B = 1+epsilon/2+(epsilon*(4+epsilon-.4)).sqrt()/2
    result = _sensitivities_f32_apriori(F, M)
    assert (~result["screen"] | (d < U/B)).all()
    assert result["efficiency_lower"] <= 10/U
