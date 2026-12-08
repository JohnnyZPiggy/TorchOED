import math

import pytest
import torch

from torchoed import ball_certificate, box_certificate, polynomial_features, simplex_certificate
from torchoed.continuous import _bernstein_max


def oracles():
    X = torch.tensor([[-1.], [0.], [1.]], dtype=torch.float64)
    grid = torch.cartesian_prod(*[X[:, 0]]*2)
    u = (105 + 5*math.sqrt(57))/192
    v = (405 + 65*math.sqrt(57))/1536
    w = torch.tensor([v/4 if bool((x != 0).all()) else
                      (u-v)/2 if bool((x != 0).any()) else 1-2*u+v for x in grid],
                     dtype=torch.float64)
    return [(X, X.new_full((3,), 1/3), "D", 3., 1.),
            (X, X.new_tensor([.25, .5, .25]), "A", 8., 1.),
            (X, X.new_tensor([.25, .5, .25]), "D", 4., .75),
            (grid, w, "D", 6., 1.)]


@pytest.mark.parametrize("case", range(4))
def test_exact_oracles(case):
    X, w, criterion, upper, bound = oracles()[case]
    for depth in (1, 2, 3):
        result = box_certificate(X, w, criterion, depth=depth)
        assert result["upper"] == pytest.approx(upper, rel=1e-12)
        assert result["efficiency_bound"] == pytest.approx(bound, rel=1e-12)
    if case == 0:
        assert box_certificate(X, w, depth=0)["upper"] == pytest.approx(9., rel=1e-12)
    if case in (0, 1):
        F = polynomial_features(X, 2)
        M = F.mT @ (w[:, None]*F)
        value = torch.linalg.slogdet(M).logabsdet if case == 0 else -torch.linalg.inv(M).trace()
        assert result["value"] == pytest.approx(float(value), rel=1e-12)
        if case == 1:
            assert result["value"] == pytest.approx(-8., rel=1e-12)


@pytest.mark.parametrize("k", (1, 2))
@pytest.mark.parametrize("seed", range(3))
def test_dense_grid_enclosure(k, seed):
    gen = torch.Generator().manual_seed(seed)
    X = 2*torch.rand(9, k, dtype=torch.float64, generator=gen)-1
    w = -torch.rand(9, dtype=torch.float64, generator=gen).log()
    w /= w.sum()  # Normalized independent Exp(1) draws are Dirichlet(1).
    F = polynomial_features(X, 2)
    H = torch.linalg.inv(F.mT @ (w[:, None]*F))
    points = torch.linspace(-1, 1, 10001 if k == 1 else 201, dtype=torch.float64)
    grid = points[:, None] if k == 1 else torch.cartesian_prod(points, points)
    G = polynomial_features(grid, 2)
    for criterion, Q in (("D", H), ("A", H@H)):
        grid_max = float((G*(G@Q)).sum(1).max())
        values = [box_certificate(X, w, criterion, depth=d)["upper"] for d in range(4)]
        assert all(v >= grid_max*(1-1e-12) for v in values)
        assert all(b <= a*(1+1e-12) for a, b in zip(values, values[1:]))


def test_moment_and_argument_boundaries():
    X, w, _, _, _ = oracles()[0]
    A = box_certificate(X, w, "A")
    I = box_certificate(X, w, "I", B=torch.eye(3, dtype=X.dtype))
    assert I == A
    for kwargs in (dict(max_elements=39), dict(depth=-1), dict(criterion="I"),
                   dict(criterion="I", B=-torch.eye(3, dtype=X.dtype)),
                   dict(criterion="A", B=torch.eye(3, dtype=X.dtype))):
        with pytest.raises(ValueError):
            box_certificate(X, w, **kwargs)
    with pytest.raises(ValueError):
        box_certificate(X, w*2)
    with pytest.raises(ValueError):
        box_certificate(X+2, w)
    with pytest.raises(ValueError):
        box_certificate(X.float(), w)
    with pytest.raises(ValueError):
        box_certificate(X*0, w)


@pytest.mark.parametrize("case", range(4))
def test_forced_tiling_oracles(case):
    X, w, criterion, upper, bound = oracles()[case]
    r = box_certificate(X, w, criterion, depth=3, max_elements=40)
    assert r["upper"] == pytest.approx(upper, rel=1e-12)
    assert r["efficiency_bound"] == pytest.approx(bound, rel=1e-12)


def test_tiled_max_and_flat_index():
    gen = torch.Generator().manual_seed(0)
    X = 2*torch.rand(12, 3, dtype=torch.float64, generator=gen)-1
    w = -torch.rand(12, dtype=X.dtype, generator=gen).log(); w /= w.sum()
    F = polynomial_features(X, 2); H = torch.linalg.inv(F.mT@(w[:, None]*F))
    tiled = _bernstein_max(H, 3, 3, X, 40)
    untiled = _bernstein_max(H, 3, 3, X, 40**3)
    assert tiled[0] == pytest.approx(untiled[0], rel=1e-12)
    assert tiled[1] == untiled[1]


def _pentagon_ball(q):
    ang = 2 * math.pi * torch.arange(5, dtype=torch.float64) / 5
    X = torch.cat((torch.zeros(1, 2, dtype=torch.float64), torch.stack((ang.cos(), ang.sin()), 1)))
    w = torch.tensor([1 - q] + [q / 5] * 5, dtype=torch.float64)
    return X, w


def test_ball_certificate_oracles():
    X, w = _pentagon_ball(5 / 6)
    vals = [ball_certificate(X, w, "D", depth=d) for d in range(6)]
    assert vals[5]["value"] == pytest.approx(math.log(3125 / 11943936), abs=1e-12)
    assert vals[4]["upper"] == pytest.approx(10.18359375, abs=1e-9)
    assert vals[5]["upper"] == pytest.approx(7.734375, abs=1e-9)
    assert all(r["upper"] >= 6 - 1e-12 and r["efficiency_bound"] == pytest.approx(6 / r["upper"], rel=1e-12) for r in vals)
    assert all(b["upper"] <= a["upper"] + 1e-12 for a, b in zip(vals, vals[1:]))

    q = 0.5
    r = ball_certificate(*_pentagon_ball(q), "D", depth=6)
    assert r["upper"] == pytest.approx(11.383247375488285, abs=1e-9)
    true_eff = math.exp((math.log(q**5 * (1 - q) / 256) - math.log(3125 / 11943936)) / 6)
    assert r["efficiency_bound"] <= 0.6 and r["efficiency_bound"] <= true_eff
    with pytest.raises(ValueError):
        ball_certificate(torch.cat((X, X.new_tensor([[1.0, 1.0]]))), torch.full((7,), 1 / 7, dtype=torch.float64))


def test_ball_certificate_dense_oracle_k3():
    gen = torch.Generator().manual_seed(0)
    def sample_ball(n):
        u = torch.randn(n, 3, dtype=torch.float64, generator=gen)
        u /= u.norm(dim=1, keepdim=True)
        return u * torch.rand(n, 1, dtype=torch.float64, generator=gen).pow(1 / 3)
    X = sample_ball(12)
    w = -torch.rand(12, dtype=torch.float64, generator=gen).log(); w /= w.sum()
    F = polynomial_features(X, 2)
    H = torch.linalg.inv(F.mT @ (w[:, None] * F))
    G = polynomial_features(sample_ball(100_000), 2)
    for criterion, Q in (("D", H), ("A", H @ H)):
        sample_max = float((G * (G @ Q)).sum(1).max())
        ball_u = ball_certificate(X, w, criterion, depth=3)["upper"]
        box_u = box_certificate(X, w, criterion, depth=3)["upper"]
        assert ball_u >= sample_max - 1e-12
        assert ball_u <= box_u + 1e-12


def test_simplex_certificate_oracles():
    nodes = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]], dtype=torch.float64)
    l1, l2 = nodes[:, 0], nodes[:, 1]
    l3 = 1.0 - l1 - l2
    F_s = torch.stack((l1, l2, l3, l1 * l2, l1 * l3, l2 * l3), dim=1)
    T = torch.linalg.solve(polynomial_features(nodes, 2), F_s)
    log_det_t = float(torch.linalg.slogdet(T).logabsdet)
    w_eq = torch.full((6,), 1 / 6, dtype=torch.float64)
    u_eq = []
    for d in range(5):
        r = simplex_certificate(nodes, w_eq, "D", depth=d)
        u_eq.append(r["upper"])
        assert r["upper"] >= 6.0 - 1e-12
        assert r["efficiency_bound"] == pytest.approx(6.0 / r["upper"], rel=0, abs=1e-15)
        assert r["value"] == pytest.approx(-math.log(4096 * 6**6) - 2 * log_det_t, rel=0, abs=1e-12)
    assert all(a >= b - 1e-12 for a, b in zip(u_eq, u_eq[1:]))
    assert u_eq[-1] <= 6.0 + 1e-3

    w_skew = torch.tensor([1 / 12, 1 / 12, 1 / 12, 1 / 4, 1 / 4, 1 / 4], dtype=torch.float64)
    u_sk = [simplex_certificate(nodes, w_skew, "D", depth=d)["upper"] for d in range(5)]
    assert all(u >= 12.0 - 1e-12 for u in u_sk)
    assert u_sk[-1] <= 12.0 + 1e-2
    print("simplex_oracle_eq:", u_eq, "simplex_oracle_skew:", u_sk)


def test_simplex_certificate_dense_oracle_k3():
    gen = torch.Generator().manual_seed(0)
    def sample_simplex(n):
        e = -torch.rand(n, 4, dtype=torch.float64, generator=gen).log()
        return (e / e.sum(1, keepdim=True))[:, :3]
    X = sample_simplex(12)
    w = -torch.rand(12, dtype=torch.float64, generator=gen).log(); w /= w.sum()
    F = polynomial_features(X, 2)
    H = torch.linalg.inv(F.mT @ (w[:, None] * F))
    verts = torch.cat((torch.zeros(1, 3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)))
    G = polynomial_features(torch.cat((sample_simplex(100_000), verts)), 2, max_elements=2_000_000)
    for criterion, Q in (("D", H), ("A", H @ H)):
        sample_max = float((G * (G @ Q)).sum(1).max())
        assert simplex_certificate(X, w, criterion, depth=2)["upper"] >= sample_max * (1 - 1e-10)
