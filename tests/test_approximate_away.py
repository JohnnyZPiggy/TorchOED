from math import sqrt

import pytest
import torch

from torchoed import approximate_design, polynomial_features
from torchoed.approximate import _exact_step


def objective(M, criterion, B):
    return torch.linalg.slogdet(M).logabsdet if criterion == 'D' else -(torch.linalg.inv(M)*B).sum((-2, -1))


@pytest.mark.parametrize('criterion,k,lo,hi,step,value', [
    ('D', 2, 0., 1., 1/9, 32/243), ('D', 0, -1., 0., -1/3, 4/27),
    ('A', 2, 0., 1., 0., 11.),
    ('A', 0, -1., 0., -(sqrt(10)-1)/(sqrt(10)+1), (sqrt(10)+1)**2/2),
])
def test_hand_steps(criterion, k, lo, hi, step, value):
    F = polynomial_features(torch.tensor([[-1.], [0.], [1.]], dtype=torch.float64))
    M = F.T @ (F.new_tensor([.5, .25, .25])[:, None]*F)
    H = torch.linalg.inv(M)
    f = F[k]
    t = _exact_step(criterion, float(f@H@f), float(f@H@H@f), float(H.trace()), 3, lo, hi)
    assert t == pytest.approx(step, rel=0, abs=1e-15)
    trial = (1-t)*M+t*torch.outer(f, f)
    actual = float(torch.linalg.det(trial) if criterion == 'D' else torch.linalg.inv(trial).trace())
    assert actual == pytest.approx(value, rel=1e-14, abs=0)
    if criterion == 'A' and k == 0:
        assert float(torch.linalg.det(trial)) == pytest.approx((1+t)*(1-t)**2/8, rel=1e-14)


def test_steps_against_dense_grid():
    g = torch.Generator().manual_seed(172)
    for seed in range(50):
        p, m = 2+seed % 2, 5+seed % 4
        F = torch.randn(m, p, generator=g, dtype=torch.float64)
        w = torch.rand(m, generator=g, dtype=F.dtype)
        w /= w.sum()
        M, Z = F.T@(w[:, None]*F), torch.randn(p, p, generator=g, dtype=F.dtype)
        H = torch.linalg.inv(M)
        d, R = (F@H*F).sum(1), F@H
        for criterion in ('D', 'A', 'I'):
            B = (Z[:1].T@Z[:1] if seed % 3 == 0 else Z.T@Z) if criterion == 'I' else torch.eye(p, dtype=F.dtype)
            h, C = (R@B*R).sum(1), float((H*B).sum())
            s = d if criterion == 'D' else h
            for k, away in ((int(s.argmax()), False), (int(s.argmin()), True)):
                lo, hi = (-float(w[k]/(1-w[k])), 0.) if away else (0., 1.)
                t = _exact_step(criterion, float(d[k]), float(h[k]), C, p, lo, hi)
                # A toward vertex is singular for p >= 2; exclude it analytically.
                grid = torch.linspace(lo, hi, 2002, dtype=F.dtype)[:-1] if not away else torch.linspace(lo, hi, 2001, dtype=F.dtype)
                ff = torch.outer(F[k], F[k])
                matrices = (1-grid[:, None, None])*M+grid[:, None, None]*ff
                matrices = matrices[torch.linalg.cholesky_ex(matrices).info == 0]
                best = float(objective(matrices, criterion, B).max())
                actual = float(objective((1-t)*M+t*ff, criterion, B))
                assert lo <= t <= hi
                assert actual >= best-1e-12*max(1., abs(best))


@pytest.mark.parametrize('criterion,weights', [('D', [1/3]*3), ('A', [.25, .5, .25])])
def test_hand_solver(criterion, weights):
    F = polynomial_features(torch.tensor([[-1.], [0.], [1.]], dtype=torch.float64))
    out = approximate_design(F, criterion, method='away')
    assert torch.allclose(out['weights'], F.new_tensor(weights), rtol=0, atol=1e-6)
    if criterion == 'A':
        assert float(out['value']) == pytest.approx(-8., rel=0, abs=1e-8)


@pytest.mark.parametrize('seed', range(3))
@pytest.mark.parametrize('criterion', ['D', 'A', 'I'])
def test_random_solver(seed, criterion):
    g = torch.Generator().manual_seed(seed)
    F = torch.randn(50, 4, generator=g, dtype=torch.float64)
    Z = torch.randn(4, 4, generator=g, dtype=F.dtype)
    B = Z.T@Z if criterion == 'I' else torch.eye(4, dtype=F.dtype)
    kwargs = dict(B=B) if criterion == 'I' else {}
    out = approximate_design(F, criterion, method='away', **kwargs)
    pair = approximate_design(F, criterion, **kwargs)
    H = torch.linalg.inv(F.T@(out['weights'][:, None]*F))
    R = F@H
    s = (R*F).sum(1) if criterion == 'D' else (R@B*R).sum(1)
    tau = 4. if criterion == 'D' else float((H*B).sum())
    assert out['efficiency_bound'] >= 1-1e-9
    assert out['efficiency_bound'] == pytest.approx(float(tau/s.max()), rel=0, abs=1e-12)
    assert float(out['value']) == pytest.approx(float(pair['value']), rel=1e-8, abs=0)
    print('solver', criterion, seed, 'iterations', out['iterations'], pair['iterations'],
          'support', int((out['weights'] > 0).sum()), int((pair['weights'] > 0).sum()))


@pytest.mark.parametrize('method,prior', [('away', True), ('unknown', False)])
def test_rejected_methods(method, prior):
    F = torch.eye(3, dtype=torch.float64)
    with pytest.raises(ValueError):
        approximate_design(F[None] if prior else F, method=method)


def test_rank_one_update_identity():
    from torchoed.approximate import _d_away_update
    g = torch.Generator().manual_seed(1112)
    errors, drops = [0., 0.], 0
    for seed in range(20):
        p, m = 2+seed % 4, 8+seed % 23
        F = torch.randn(m, p, generator=g, dtype=torch.float64)
        w = torch.rand(m, generator=g, dtype=F.dtype)+.1
        w /= w.sum()
        M = F.T@(w[:, None]*F)
        H = torch.linalg.inv(M)
        d = (F@H*F).sum(1)
        for k, away in ((int(d.argmax()), False), (int(d.argmin()), True)):
            lo, hi = (-float(w[k]/(1-w[k])), 0.) if away else (0., 1.)
            t = lo if away and seed < 3 else _exact_step('D', float(d[k]), 0., 0., p, lo, hi)
            drops += int(away and t == lo)
            updated = _d_away_update(F, H, d, k, t)
            inverse = torch.linalg.inv((1-t)*M+t*torch.outer(F[k], F[k]))
            for j, (actual, ref) in enumerate(zip(updated, (inverse, (F@inverse*F).sum(1)))):
                torch.testing.assert_close(actual, ref, rtol=1e-10, atol=0)
                errors[j] = max(errors[j], float(((actual-ref).abs()/ref.abs()).max()))
    assert drops >= 3
    print('update maximum relative errors H,d', errors, 'drop steps', drops)


@pytest.mark.parametrize('seed,m,p', [(0, 50, 4), (1, 50, 4), (2, 50, 4), (3, 2000, 6)])
def test_updated_d_solver(seed, m, p):
    F = torch.randn(m, p, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    out = approximate_design(F, method='away')
    pair = approximate_design(F)
    H = torch.linalg.inv(F.T@(out['weights'][:, None]*F))
    bound = float(p/(F@H*F).sum(1).max())
    assert out['efficiency_bound'] >= 1-1e-9
    assert out['efficiency_bound'] == pytest.approx(bound, rel=0, abs=1e-12)
    assert float(out['value']) == pytest.approx(float(pair['value']), rel=1e-8, abs=0)


def test_ai_away_identity():
    from torchoed.approximate import _ai_away_update
    g = torch.Generator().manual_seed(1118)
    errors, drops = [0.]*4, 0
    for seed in range(20):
        p, m = 2+seed % 4, 8+seed % 23
        F = torch.randn(m, p, generator=g, dtype=torch.float64)
        w = torch.rand(m, generator=g, dtype=F.dtype)+.1
        w /= w.sum()
        M = F.T@(w[:, None]*F)
        H = torch.linalg.inv(M)
        G = torch.randn(p, 2, generator=g, dtype=F.dtype)
        for B in (torch.eye(p, dtype=F.dtype), G@G.T):
            R = F@H
            s, tau = (R@B*R).sum(1), (H*B).sum()
            for k, away in ((int(s.argmax()), False), (int(s.argmin()), True)):
                lo, hi = (-float(w[k]/(1-w[k])), 0.) if away else (0., 1.)
                t = lo if away and seed < 3 else _exact_step('I', float(F[k]@H@F[k]), float(s[k]), float(tau), p, lo, hi)
                drops += int(away and t == lo)
                actual = _ai_away_update(F, B, (H, R, s, tau), k, t)
                h = torch.linalg.inv((1-t)*M+t*torch.outer(F[k], F[k]))
                r = F@h
                for j, (value, ref) in enumerate(zip(actual, (h, r, (r@B*r).sum(1), (h*B).sum()))):
                    torch.testing.assert_close(value, ref, rtol=1e-10, atol=0)
                    errors[j] = max(errors[j], float(((value-ref).abs()/ref.abs()).max()))
    assert drops >= 3
    print('AI maximum relative errors H,R,s,tau', errors, 'drop steps', drops)


@pytest.mark.parametrize('criterion', ['A', 'I'])
@pytest.mark.parametrize('seed,m,p', [(0, 50, 4), (1, 50, 4), (2, 50, 4), (3, 2000, 6)])
def test_updated_ai_solver(criterion, seed, m, p):
    F = torch.randn(m, p, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    G = torch.randn(p, p, generator=torch.Generator().manual_seed(100), dtype=F.dtype)
    B = G@G.T/p if criterion == 'I' else torch.eye(p, dtype=F.dtype)
    kwargs = dict(B=B) if criterion == 'I' else {}
    out = approximate_design(F, criterion, method='away', **kwargs)
    pair = approximate_design(F, criterion, **kwargs)
    H = torch.linalg.inv(F.T@(out['weights'][:, None]*F))
    R = F@H
    bound = float((H*B).sum()/(R@B*R).sum(1).max())
    assert out['efficiency_bound'] >= 1-1e-9
    assert out['efficiency_bound'] == pytest.approx(bound, rel=0, abs=1e-12)
    assert float(out['value']) == pytest.approx(float(pair['value']), rel=1e-8, abs=0)
