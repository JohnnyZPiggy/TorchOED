"""Tests for exact finite EVSI, EVPI, regret and i.i.d. repeats (P13 gate §254)."""

from fractions import Fraction
from itertools import product
import random

import torch

from torchoed import evsi


def _frac_simplex(rng: random.Random, n: int) -> list[Fraction]:
    while True:
        nums = [rng.randint(0, 5) for _ in range(n)]
        if sum(nums) > 0:
            return [Fraction(v, sum(nums)) for v in nums]


def _frac_oracle(prior: list[Fraction], P: list[list[Fraction]], U: list[list[Fraction]], repeats: int):
    """Independent exact Fraction oracle enumerating all Y^repeats sequences via posteriors."""
    K, J, Y = len(prior), len(U), len(P[0])
    baseline = max(sum(U[a][k] * prior[k] for k in range(K)) for a in range(J))
    u_star = [max(U[a][k] for a in range(J)) for k in range(K)]
    evpi = sum(prior[k] * u_star[k] for k in range(K)) - baseline
    L = [[u_star[k] - U[a][k] for k in range(K)] for a in range(J)]
    value = regret = Fraction(0)
    for seq in product(range(Y), repeat=repeats):
        joint = []
        for k in range(K):
            prob = prior[k]
            for y in seq:
                prob *= P[k][y]
            joint.append(prob)
        py = sum(joint)
        if py == 0:
            continue
        post = [j / py for j in joint]
        value += py * max(sum(U[a][k] * post[k] for k in range(K)) for a in range(J))
        regret += py * min(sum(L[a][k] * post[k] for k in range(K)) for a in range(J))
    return value - baseline, evpi, regret


def _t(x) -> torch.Tensor:
    return torch.tensor([[float(v) for v in r] for r in x] if isinstance(x[0], list) else [float(v) for v in x], dtype=torch.float64)


def _sample_case(rng: random.Random):
    K, J, Y0, Y1, n = rng.randint(2, 4), rng.randint(2, 4), rng.randint(2, 4), rng.randint(2, 4), rng.randint(1, 3)
    prior = _frac_simplex(rng, K)
    U = [[Fraction(rng.randint(-5, 5), rng.randint(1, 10)) for _ in range(K)] for _ in range(J)]
    P0 = [_frac_simplex(rng, Y0) for _ in range(K)]
    P1 = [_frac_simplex(rng, Y1) for _ in range(K)]
    return prior, [P0, P1], U, n


def test_evsi_gate_254_f_toys() -> None:
    prior = torch.tensor([3 / 5, 2 / 5], dtype=torch.float64)
    P = torch.tensor([[4 / 5, 1 / 5], [1 / 10, 9 / 10]], dtype=torch.float64)
    U = torch.eye(2, dtype=torch.float64)
    for n, target in ((1, 6 / 25), (2, 3 / 10), (3, 204 / 625)):
        out = evsi(prior, P, U, repeats=n)
        assert abs(float(out["gross"][0]) - target) <= 1e-15
        assert abs(float(out["evpi"]) - 2 / 5) <= 1e-15

    out3 = evsi(
        torch.full((3,), 1 / 3, dtype=torch.float64),
        [torch.eye(3, dtype=torch.float64), torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)],
        torch.eye(3, dtype=torch.float64),
        cost=torch.tensor([1 / 4, 1 / 12], dtype=torch.float64),
    )
    assert torch.allclose(out3["gross"], torch.tensor([2 / 3, 1 / 3], dtype=torch.float64), atol=1e-15, rtol=0.0)
    assert torch.allclose(out3["net"], torch.tensor([5 / 12, 1 / 4], dtype=torch.float64), atol=1e-15, rtol=0.0)
    assert int(out3["best"]) == 0


def test_evsi_random_exact_and_blackwell() -> None:
    rng = random.Random(254)
    for _ in range(50):
        prior_f, Ps_f, U_f, n = _sample_case(rng)
        prior_t, Ps_t, U_t = _t(prior_f), [_t(P) for P in Ps_f], _t(U_f)
        out = evsi(prior_t, Ps_t, U_t, repeats=n)
        for idx, P_f in enumerate(Ps_f):
            gross_f, evpi_f, _ = _frac_oracle(prior_f, P_f, U_f, n)
            g, e = float(out["gross"][idx]), float(out["evpi"])
            assert abs(g - float(gross_f)) <= 1e-12
            assert abs(e - float(evpi_f)) <= 1e-12
            assert -1e-12 <= g <= e + 1e-12
        if n > 1:
            prev = evsi(prior_t, Ps_t, U_t, repeats=n - 1)
            assert bool((out["gross"] >= prev["gross"] - 1e-12).all())
        Y0 = Ps_t[0].shape[1]
        G = _t([_frac_simplex(rng, Y0) for _ in range(Y0)])
        assert float(evsi(prior_t, Ps_t[0] @ G, U_t)["gross"][0]) <= float(evsi(prior_t, Ps_t[0], U_t)["gross"][0]) + 1e-12


def test_evsi_regret_identity() -> None:
    rng = random.Random(254)
    for _ in range(50):
        prior_f, Ps_f, U_f, n = _sample_case(rng)
        out = evsi(_t(prior_f), [_t(P) for P in Ps_f], _t(U_f), repeats=n)
        for idx, P_f in enumerate(Ps_f):
            _, _, regret_f = _frac_oracle(prior_f, P_f, U_f, n)
            assert abs(float(out["regret"][idx]) - float(regret_f)) <= 1e-12
