"""Independent §240 oracles and PDHG certificate checks."""
import pytest
import torch

from torchoed import approximate_design
from torchoed.solvers.pdhg import _pdhg_bounds, _pdhg_step


def _quadratic(x):
    return torch.stack((torch.ones_like(x), x, x.square()), dim=1)


@pytest.mark.parametrize(("criterion", "expected"), [
    ("D", [[.516231431452, .210628233298, .273140335249],
           [.528298335771, .173959773740, .297741890489]]),
    ("A", [[.515943744401, .210775429276, .273280826323],
           [.527164594823, .174586390610, .298249014567]]),
])
def test_section_240_steps(criterion, expected):
    F = _quadratic(torch.tensor([-1, 0, 1], dtype=torch.float64))
    w = F.new_tensor([.5, .25, .25])
    w_bar, S = w, torch.eye(3, dtype=F.dtype)
    for reference in expected:
        w, w_bar, S = _pdhg_step(F, criterion, w, w_bar, S, 1 / 8, 1 / 32)
        torch.testing.assert_close(w, F.new_tensor(reference), atol=1e-10, rtol=0)


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_pdhg_exact_quadratic_optimum(criterion):
    F = _quadratic(torch.linspace(-1, 1, 21, dtype=torch.float64))
    result = approximate_design(F, criterion, method="pdhg", tol=1e-3, max_iter=20000)
    M = F.mT @ (result["weights"][:, None] * F)
    if criterion == "D":
        efficiency = (torch.linalg.det(M) / (4 / 27)).pow(1 / 3)
    else:
        efficiency = 8 / torch.linalg.inv(M).trace()
    print(criterion, result["iterations"], result["efficiency_bound"], float(efficiency))
    assert result["efficiency_bound"] >= .999
    assert efficiency >= result["efficiency_bound"] - 1e-12


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_pdhg_bounds_every_iterate(criterion):
    F = torch.randn(15, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(240))
    optimum = approximate_design(F, criterion, method="multiplicative", tol=1e-12)
    eye = torch.eye(3, dtype=F.dtype)
    w = F.new_full((len(F),), 1 / len(F))
    w_bar, S = w, eye
    sigma = 1 / (1 + F.square().sum())
    average_w, average_S = torch.zeros_like(w), torch.zeros_like(S)
    for k in range(1, 301):
        w, w_bar, S = _pdhg_step(F, criterion, w, w_bar, S, sigma, sigma / 4)
        average_w += (w - average_w) / k
        average_S += (S - average_S) / k
        for design, dual in ((w, S), (average_w, average_S)):
            _, bound_p, bound_d = _pdhg_bounds(F, criterion, design, dual, eye)
            M = F.mT @ (design[:, None] * F)
            if criterion == "D":
                efficiency = ((torch.linalg.slogdet(M).logabsdet - optimum["value"]) / 3).exp()
            else:
                efficiency = -optimum["value"] / torch.linalg.inv(M).trace()
            assert bound_p <= efficiency + 1e-10
            assert bound_d <= efficiency + 1e-10


def test_pdhg_unbatched_certificate_matches_dense_sensitivity():
    F = torch.randn(2_000, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(1758))
    eye = torch.eye(F.shape[1], dtype=F.dtype)
    for criterion in ("D", "A"):
        result = approximate_design(F, criterion, method="pdhg", max_iter=50)
        assert result["efficiency_bound"] <= 1
        w = result["weights"]
        M = F.mT @ (w[:, None] * F)
        expected = F.shape[1] / (F * torch.linalg.solve(M, F.mT).mT).sum(1).max()
        _, primal, _ = _pdhg_bounds(F, "D", w, eye, eye)
        torch.testing.assert_close(primal, expected, rtol=1e-12, atol=0)
