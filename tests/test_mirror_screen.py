import pytest
import torch

from torchoed import approximate_design
from torchoed.certificates.screening import screen_d
from torchoed.solvers.multiplicative import _burg_step


def quadratic_fixture():
    x = torch.linspace(-1, 1, 5, dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x.square()), dim=1)


def test_section237_screening_oracle():
    F = quadratic_fixture()
    w = F.new_full((5,), .2)
    for step in range(12):
        M = F.mT @ (w[:, None] * F)
        w = _burg_step(w, -(F * torch.linalg.solve(M, F.mT).mT).sum(1), 1.)
        if step == 10:
            assert not screen_d(F, w)[[1, 3]].any()
    assert screen_d(F, w)[[1, 3]].all()
    expected = F.new_tensor([.314089146703787, .0630808011450167, .245660104302393,
                             .0630808011450167, .314089146703787])
    torch.testing.assert_close(w, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("criterion,support", [("D", (1/3, 1/3, 1/3)), ("A", (.25, .5, .25))])
def test_mirror_screen_quadratic(criterion, support):
    F = quadratic_fixture()
    r = approximate_design(F, criterion, method="mirror", screen_every=1, tol=1e-10)
    assert r["weights"][[1, 3]].count_nonzero() == 0
    torch.testing.assert_close(r["weights"][[0, 2, 4]], F.new_tensor(support), rtol=0, atol=1e-6)


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_mirror_screen_full_certificate(criterion):
    F = torch.randn(400, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(237))
    r = approximate_design(F, criterion, method="mirror", screen_every=5, tol=1e-8)
    plain = approximate_design(F, criterion, method="mirror", tol=1e-8)
    oracle = approximate_design(F, criterion, method="multiplicative", tol=1e-10)
    if criterion == "D":
        assert float(r["value"]) == pytest.approx(float(oracle["value"]), rel=1e-7, abs=0)
        assert r["efficiency_bound"] >= 1 - 1e-8
    else:
        assert (oracle["weights"][r["weights"] == 0] <= 1e-8).all()
        oracle_M = F.mT @ (oracle["weights"][:, None] * F)
        screened_M = F.mT @ (r["weights"][:, None] * F)
        true_efficiency = torch.linalg.inv(oracle_M).trace() / torch.linalg.inv(screened_M).trace()
        assert r["efficiency_bound"] <= true_efficiency + 1e-9
        assert r["efficiency_bound"] >= plain["efficiency_bound"]

    print(criterion, [(row["iterations"], float(row["value"]), row["efficiency_bound"])
                      for row in (r, plain, oracle)],
          float(true_efficiency) if criterion == "A" else None)
    assert (r["weights"] == 0).any()
    M = F.mT @ (r["weights"][:, None] * F)
    H = torch.linalg.inv(M)
    R = F @ H
    beta = 6 / (F * R).sum(1).max() if criterion == "D" else H.trace() / R.square().sum(1).max()
    assert r["efficiency_bound"] == pytest.approx(float(beta), abs=1e-12, rel=0)
