import torch

from torchoed.operators.information import _sensitivities_f32


def _reference(F, M):
    return (F * torch.linalg.solve(M, F.mT).mT).sum(-1)


def _screen(d, p):
    U = d.max().clamp_min(p)
    epsilon = U - p
    B = 1 + epsilon / 2 + (epsilon * (4 + epsilon - 4 / p)).sqrt() / 2
    return d < U / B


def test_intervals():
    generator = torch.Generator().manual_seed(250)
    for i in range(30):
        p = (2, 10, 30)[i % 3]
        m = 200 + 60 * i
        F = torch.randn(m, p, generator=generator, dtype=torch.float64)
        F *= 10 ** torch.linspace(0, 3, p, dtype=F.dtype)
        weights = torch.rand(m, generator=generator, dtype=F.dtype)
        weights /= weights.sum()
        M = F.mT @ (weights[:, None] * F)
        reference = _reference(F, M)
        result = _sensitivities_f32(F, M)
        assert (result["lower"] <= reference).all()
        assert (reference <= result["upper"]).all()
        assert ((result["d"] - reference).abs() <= result["upper"] - result["lower"]).all()


def test_exact_diagonal():
    F = torch.ones((1, 2), dtype=torch.float64)
    result = _sensitivities_f32(F, F.new_tensor([[4., 0.], [0., 1.]]))
    assert result["lower"].item() <= 1.25 <= result["upper"].item()
    assert (result["upper"] - result["lower"]).item() <= 1e-5


def test_screening_and_efficiency():
    F = torch.randn(10_000, 10, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    M = F.mT @ F / F.shape[0]
    d = _reference(F, M)
    result = _sensitivities_f32(F, M)
    assert (~result["screen"] | _screen(d, 10)).all()
    assert result["efficiency_lower"] <= 10 / d.max().clamp_min(10)
    x = torch.linspace(-1, 1, 41, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    support = torch.tensor([0, 20, 40])
    S = F[support]
    result = _sensitivities_f32(F, S.mT @ S / 3)
    assert not result["screen"][support].any()
    assert result["efficiency_lower"] >= 1 - 1e-5
