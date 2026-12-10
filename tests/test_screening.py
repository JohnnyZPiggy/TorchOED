import torch

import torchoed as t
from torchoed.certificates.screening import screen_d, screen_e, screen_kiefer, screen_maximin


def test_oracle_189g():
    F = torch.tensor([[[2.0], [1.0]], [[3.0], [1.0]]], dtype=torch.float64)
    w = torch.tensor([0.5, 0.5], dtype=torch.float64)
    assert screen_maximin(F, w).tolist() == [False, True]
    assert screen_d(F[0], w).tolist() == [False, True]


def test_screen_d_safety_quadratic_and_random():
    x = torch.linspace(-1.0, 1.0, 201, dtype=torch.float64)
    F_q = torch.stack([torch.ones_like(x), x, x.square()], dim=1)
    w_opt = t.approximate_design(F_q, "D", tol=1e-12)["weights"]
    u_q = torch.full((201,), 1.0 / 201, dtype=torch.float64)
    support = torch.tensor([0, 100, 200])
    assert not bool(screen_d(F_q, u_q)[support].any())
    for frac in torch.linspace(0.0, 1.0, 30, dtype=torch.float64):
        w = (1.0 - frac) * u_q + frac * w_opt
        mask = screen_d(F_q, w)
        assert not bool((w_opt[mask] > 1e-9).any())
    mask_opt = screen_d(F_q, w_opt)
    expected = torch.ones(201, dtype=torch.bool)
    expected[support] = False
    assert torch.equal(mask_opt, expected)

    for s, p in enumerate((2, 3, 4, 2, 3)):
        F = torch.randn(60, p, generator=torch.Generator().manual_seed(s), dtype=torch.float64)
        w_opt = t.approximate_design(F, "D", tol=1e-12)["weights"]
        u = torch.full((60,), 1.0 / 60, dtype=torch.float64)
        for frac in torch.linspace(0.0, 1.0, 30, dtype=torch.float64):
            mask = screen_d(F, (1.0 - frac) * u + frac * w_opt)
            assert not bool((w_opt[mask] > 1e-9).any())


def test_screen_maximin_safety():
    for s in (4, 8, 17, 22, 27):
        g = torch.Generator().manual_seed(s)
        base = torch.randn(40, 2, generator=g, dtype=torch.float64)
        F = torch.stack([base, base + 0.5 * torch.randn(40, 2, generator=g, dtype=torch.float64)])
        c = torch.tensor([
            -float(t.d_optimality(t.weighted_information(F[j], t.approximate_design(F[j], "D", tol=1e-12)["weights"]))) / 2.0
            for j in range(2)
        ], dtype=torch.float64)
        res = t.maximin_design(F, "D", tol=1e-9, max_iter=100_000)
        assert res["ratio_bound"] >= 1.0 - 1e-6
        w_ref, u = res["weights"], torch.full((40,), 1.0 / 40, dtype=torch.float64)
        for frac in torch.linspace(0.0, 1.0, 20, dtype=torch.float64):
            mask = screen_maximin(F, (1.0 - frac) * u + frac * w_ref, c=c)
            assert not bool((w_ref[mask] > 1e-6).any())


def test_screen_kiefer_and_e_oracle_190d():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack([torch.ones_like(x), x, x.square()], dim=1)
    u = torch.full((5,), 0.2, dtype=torch.float64)
    assert screen_kiefer(F, torch.tensor([0.25, 0.0, 0.5, 0.0, 0.25], dtype=torch.float64), -1.0).tolist() == [False, True, False, True, False]
    assert not bool(screen_kiefer(F, u, -1.0).any())
    v = torch.tensor([1.0, 0.0, -2.0], dtype=torch.float64)
    assert screen_e(F, torch.tensor([0.2, 0.0, 0.6, 0.0, 0.2], dtype=torch.float64), torch.outer(v, v) / 5.0).tolist() == [False, True, False, True, False]
    assert not bool(screen_e(F, u, torch.eye(3, dtype=torch.float64) / 3.0).any())


def test_screen_kiefer_safety_a_opt():
    for s in range(5):
        F = torch.randn(30, 3, generator=torch.Generator().manual_seed(s), dtype=torch.float64)
        w_opt = t.approximate_design(F, "A", tol=1e-12)["weights"]
        u = torch.full((30,), 1.0 / 30, dtype=torch.float64)
        for frac in torch.linspace(0.0, 1.0, 30, dtype=torch.float64):
            mask = screen_kiefer(F, (1.0 - frac) * u + frac * w_opt, -1.0)
            assert not bool((w_opt[mask] > 1e-9).any())


def test_screen_e_counterexample_190b():
    F = torch.eye(2, dtype=torch.float64)
    w = torch.tensor([0.5, 0.5], dtype=torch.float64)
    E = torch.diag(torch.tensor([0.6, 0.4], dtype=torch.float64))
    assert not bool(screen_e(F, w, E).any())


def _screen_kiefer_190a(F: torch.Tensor, w: torch.Tensor, q: float) -> torch.Tensor:
    r = -q
    lam, U = torch.linalg.eigh(t.weighted_information(F, w))
    S = (lam ** (-r)).sum()
    d = ((F @ U).square() * (lam ** (-r - 1.0))).sum(dim=-1)
    D, rn2 = d.max(), F.square().sum(dim=-1)
    R, m_s = rn2.max(), S ** (-1.0 / r)
    c = r * (r + 1.0) * (R ** (-r - 2.0))
    e = (2.0 * r * (D - S).clamp_min(0.0) / c).sqrt()
    return d + rn2 * (r + 1.0) * (m_s ** (-r - 2.0)) * e < S * ((D / S) ** (-r)) * (1.0 - 1e-9)


def test_screen_kiefer_193_safety_and_dominance():
    fracs = torch.linspace(0.0, 1.0, 30, dtype=torch.float64)
    for q in (-0.5, -1.0, -2.0):
        r, new_tot, old_tot = -q, 0, 0
        for s in range(5):
            F = torch.randn(30, 3, generator=torch.Generator().manual_seed(193 + s), dtype=torch.float64)
            w = torch.full((30,), 1.0 / 30, dtype=torch.float64)
            for _ in range(20_000):
                lam, U = torch.linalg.eigh(t.weighted_information(F, w))
                S = (lam ** (-r)).sum()
                d = ((F @ U).square() * (lam ** (-r - 1.0))).sum(dim=-1)
                if float(d.max() / S - 1.0) < 1e-11:
                    break
                w = w * (d / S) ** (1.0 / (r + 1.0))
                w = w / w.sum()
            lam, U = torch.linalg.eigh(t.weighted_information(F, w))
            S = (lam ** (-r)).sum()
            D = ((F @ U).square() * (lam ** (-r - 1.0))).sum(dim=-1).max()
            assert float(D / S - 1.0) < 1e-10
            if q == -1.0:
                w_a = t.approximate_design(F, "A", tol=1e-12)["weights"]
                assert float((w - w_a).abs().max()) < 1e-6
            u = torch.full((30,), 1.0 / 30, dtype=torch.float64)
            for frac in fracs:
                wt = (1.0 - frac) * u + frac * w
                m_new, m_old = screen_kiefer(F, wt, q), _screen_kiefer_190a(F, wt, q)
                assert not bool((w[m_new] > 1e-9).any())
                assert bool((m_new | ~m_old).all())
                new_tot += int(m_new.sum())
                old_tot += int(m_old.sum())
        if q == -1.0:
            assert new_tot > old_tot
