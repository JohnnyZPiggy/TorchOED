"""Malitsky–Pock linesearch oracle and certified speed checks (§241)."""
import pytest
import torch

from torchoed import approximate_design
from torchoed.solvers.pdhg import _pdhg_linesearch_step


def test_section_241_two_accepted_steps():
    F = torch.tensor([[1, -1, 1], [1, 0, 0], [1, 1, 1]], dtype=torch.float64)
    w = F.new_tensor([.5, .25, .25])
    S = F.new_tensor([[4, 0, -4], [0, 1.5, .5], [-4, .5, 5.5]])
    steps = [
        (.339552676326, [.047263098232, .476368450884, .476368450884], S.clone()),
        (.392995028163, [.129412233905, .646363889929, .224223876166],
         F.new_tensor([[3.962055504872, -.160637769645, -3.961243595608],
                       [-.160637769645, 1.545481535609, .330304556590],
                       [-3.961243595608, .330304556590, 5.539773705437]])),
    ]
    t = theta = 1.
    for expected_t, expected_w, expected_S in steps:
        w, S, t, theta = _pdhg_linesearch_step(F, "D", w, S, t, theta)
        assert t == pytest.approx(expected_t, rel=0, abs=1e-10)
        torch.testing.assert_close(w, F.new_tensor(expected_w), rtol=0, atol=1e-10)
        torch.testing.assert_close(S, expected_S, rtol=0, atol=1e-10)


@pytest.mark.parametrize(("criterion", "tol"), [("D", 1e-6), ("A", 1e-3)])
def test_linesearch_certifies_quadratic(criterion, tol):
    x = torch.linspace(-1, 1, 21, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    result = approximate_design(F, criterion, method="pdhg", tol=tol, max_iter=1000)
    M = F.mT @ (result["weights"][:, None] * F)
    if criterion == "D":
        true_efficiency = (torch.linalg.det(M) / (4 / 27)).pow(1 / 3)
    else:
        true_efficiency = 8 / torch.linalg.inv(M).trace()
    bound = result["efficiency_bound"]
    print(criterion, result["iterations"], bound, float(true_efficiency))
    assert bound >= 1 - tol
    assert true_efficiency >= bound - 1e-12
