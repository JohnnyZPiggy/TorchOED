"""§182 Taylor ball-certificate tests."""
import math
import pytest
import torch

from torchoed import ball_certificate, polynomial_features
from torchoed.continuous import _ball_taylor_level


def _pentagon_ball(q: float) -> tuple[torch.Tensor, torch.Tensor]:
    ang = 2 * math.pi * torch.arange(5, dtype=torch.float64) / 5
    X = torch.cat((torch.zeros(1, 2, dtype=torch.float64), torch.stack((ang.cos(), ang.sin()), 1)))
    return X, torch.tensor([1.0 - q] + [q / 5.0] * 5, dtype=torch.float64)


def _generic_H(Q: torch.Tensor, k: int) -> float:
    exps = ([(0,) * k] + [tuple(int(i == r) for i in range(k)) for r in range(k)]
            + [tuple(2 * int(i == r) for i in range(k)) for r in range(k)]
            + [tuple(int(i in (r, s)) for i in range(k)) for r in range(k) for s in range(r + 1, k)])
    mono: dict[tuple[int, ...], float] = {}
    for a, ea in enumerate(exps):
        for b, eb in enumerate(exps):
            key = tuple(ea[i] + eb[i] for i in range(k))
            mono[key] = mono.get(key, 0.0) + float(Q[a, b])
    return math.sqrt(sum(
        sum(abs(c) * (e[r] * (e[r] - 1) if r == s else e[r] * e[s]) for e, c in mono.items()) ** 2
        for r in range(k) for s in range(k)
    ))


def test_section_182e_table():
    expected = {
        5 / 6: ([390.0, 102.0, 30.0, 12.0, 7.5, 6.375, 6.09375], 1e-6),
        0.5: ([386.0, 98.0, 31.3137, 15.5923, 11.4738, 10.3684, 10.0936], 1e-4),
    }
    for q, (refs, rtol) in expected.items():
        X, w = _pentagon_ball(q)
        F = polynomial_features(X, 2)
        Q = torch.linalg.inv(F.mT @ (w[:, None] * F))
        b, c = 2.0 / q - 2.0 / (1.0 - q), 1.0 / (1.0 - q) + 3.0 / q
        H_rad = max(abs(2 * b), abs(2 * b + 4 * c), abs(2 * b + 12 * c))
        vals = [_ball_taylor_level(Q, 2, lvl, X.device, X.dtype, H=H_rad, bisections=80) for lvl in range(7)]
        for lvl, (got, want) in enumerate(zip(vals, refs)):
            assert got == pytest.approx(want, rel=(1e-6 if lvl < 2 else rtol))


def test_public_ball_taylor_bounds():
    for q, true_max in ((5 / 6, 6.0), (0.5, 10.0)):
        X, w = _pentagon_ball(q)
        F = polynomial_features(X, 2)
        Q = torch.linalg.inv(F.mT @ (w[:, None] * F))
        H_gen = _generic_H(Q, 2)
        res = ball_certificate(X, w, "D", depth=6, method="taylor")
        assert res["upper"] >= true_max - 1e-12
        assert res["upper"] - true_max <= 4.0 * (H_gen * 2 + 1.0) * (4.0**-6) + 1e-12
        assert res["efficiency_bound"] <= 1.0 + 1e-12


def test_taylor_vs_bernstein_a_and_i():
    gen = torch.Generator().manual_seed(0)
    def sample_ball(n: int) -> torch.Tensor:
        u = torch.randn(n, 3, dtype=torch.float64, generator=gen)
        return (u / u.norm(dim=1, keepdim=True)) * torch.rand(n, 1, dtype=torch.float64, generator=gen).pow(1 / 3)
    X = sample_ball(12)
    w = -torch.rand(12, dtype=torch.float64, generator=gen).log()
    w /= w.sum()
    F = polynomial_features(X, 2)
    M_inv = torch.linalg.inv(F.mT @ (w[:, None] * F))
    G = polynomial_features(sample_ball(20_000), 2)
    B_i = G.mT @ G / len(G)
    for crit, B, Q in (("A", None, M_inv @ M_inv), ("I", B_i, M_inv @ B_i @ M_inv)):
        sample_max = float((G * (G @ Q)).sum(1).max())
        u_tay = ball_certificate(X, w, crit, B=B, depth=6, method="taylor")["upper"]
        u_bern = ball_certificate(X, w, crit, B=B, depth=3, method="bernstein")["upper"]
        assert sample_max - 1e-12 <= u_tay <= u_bern + 1e-12


def test_ball_certificate_invalid_method():
    X, w = _pentagon_ball(5 / 6)
    with pytest.raises(ValueError):
        ball_certificate(X, w, "D", method="foo")
