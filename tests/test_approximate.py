import csv
import json
import itertools
import math
from fractions import Fraction as Q
from pathlib import Path

import pytest
import torch
from torchoed.approximate import _ai_rank_update, _d_rank_update

from torchoed import (approximate_design, a_optimality, d_optimality,
                      i_optimality, weighted_information, efficient_rounding, exact_information)


def test_rounding_fraction_oracle():
    for w in ([Q(1, 3)]*3, [Q(1, 4), Q(1, 2), Q(1, 4)], [Q(1, 7), Q(2, 7), Q(4, 7)]):
        for n in (3, 4, 5, 8):
            c = [math.ceil((n-Q(len(w), 2))*v) for v in w]
            while sum(c) != n:
                j = min(range(3), key=lambda i: c[i]/w[i]) if sum(c) < n else max(range(3), key=lambda i: (c[i]-1)/w[i])
                c[j] += 1 if sum(c) < n else -1
            epsilon = max(min(Q(a, n)/v for a, v in zip(t, w))
                          for t in itertools.product(range(n+1), repeat=3) if sum(t) == n)
            r = efficient_rounding(torch.tensor([float(v) for v in w], dtype=torch.float64), n)
            assert r['counts'].tolist() == c
            assert abs(r['epsilon']-float(epsilon)) < 1e-12


def test_rounding_a_efficiency():
    x = torch.linspace(-1, 1, 101, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x*x), 1)
    w = torch.zeros_like(x); w[[0, 50, 100]] = x.new_tensor([.25, .5, .25])
    r = efficient_rounding(w, 10)
    assert len(r['ids']) == 10 and bool((r['ids'][1:] >= r['ids'][:-1]).all())
    M = exact_information(F, r['ids'], normalized=True, allow_repeats=True)
    assert torch.trace(torch.linalg.inv(weighted_information(F, w)))/torch.trace(torch.linalg.inv(M)) >= r['epsilon']
    torch.testing.assert_close(a_optimality(M), -torch.trace(torch.linalg.inv(M)))


def square_problem():
    g = torch.Generator().manual_seed(676)
    F = torch.randint(-3, 4, (3, 3), generator=g).double()
    B = torch.tensor([[2., 1., 0.], [1., 3., 1.], [0., 1., 4.]], dtype=torch.float64)
    inv = torch.linalg.inv(F)
    root = (inv.mT @ B @ inv).diagonal().sqrt()
    return F, B, root / root.sum()


def test_ai_rank_update_supplied_oracle():
    F = torch.tensor([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=torch.float64)
    H = F.new_tensor([[4/3, 0], [0, 4/3]])
    R = F @ H
    expected_H = F.new_tensor([[56, -8], [-8, 48]]) / 41
    for diagonal, numerator, trace, bound in [([1, 1], [3200, 2368, 3904, 7232], 104, 533/904),
                                               ([2, 3], [6464, 7040, 9408, 17600], 256, 164/275)]:
        B = torch.diag(F.new_tensor(diagonal))
        state = H, R, (R * (R @ B)).sum(1), (B * H).sum()
        h, r, s, tau = _ai_rank_update(F, B, state, 2, 0, 1/8)
        for actual, expected in [(h, expected_H), (r, F @ expected_H),
                                 (s, F.new_tensor(numerator)/1681), (tau, F.new_tensor(trace/41)),
                                 (tau/s.max(), F.new_tensor(bound))]:
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        assert _ai_rank_update(F, B, state, 2, 0, 2)[0] is None


def test_d_rank_updates_dense_oracle():
    F = torch.randn(40, 5, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    w = F.new_full((40,), 1/40)
    H = torch.linalg.inv(F.mT @ (w[:, None] * F))
    d = (F * (F @ H)).sum(1)
    for k in range(30):
        a, b = k, (k + 7) % 40
        H, d = _d_rank_update(F, H, d, a, b, .001)
        w[a] += .001
        w[b] -= .001
    dense = torch.linalg.inv(F.mT @ (w[:, None] * F))
    torch.testing.assert_close(H, dense, rtol=0, atol=1e-12)
    torch.testing.assert_close(d, (F * (F @ dense)).sum(1), rtol=0, atol=1e-12)


def test_d_rank_updates_preserve_symmetric_weights(monkeypatch):
    root = Path(__file__).resolve().parents[1] / 'reports/w21-optimaldesign-refs'
    with (root/'Fx.csv').open(newline='') as stream:
        F = torch.tensor([json.loads(r['features']) for r in csv.DictReader(stream)
                          if r['problem'] == 'P2'], dtype=torch.float64)
    updated = approximate_design(F)
    monkeypatch.setattr('torchoed.approximate._d_rank_update',
                        lambda F, H, d, a, b, alpha: (None, d))
    refreshed = approximate_design(F)
    torch.testing.assert_close(updated['weights'], refreshed['weights'], rtol=0, atol=1e-10)
    assert updated['efficiency_bound'] >= 1 - 1e-9


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_square_closed_forms(device):
    F, B, optimum = square_problem()
    F, B, optimum = F.to(device), B.to(device), optimum.to(device)
    assert torch.allclose(approximate_design(F)['weights'], F.new_full((3,), 1/3), atol=1e-10, rtol=0)
    a_weights = torch.linalg.inv(F).square().sum(0).sqrt()
    a_weights = a_weights / a_weights.sum()
    assert torch.allclose(approximate_design(F, 'A', tol=1e-12)['weights'], a_weights, atol=1e-10, rtol=0)
    assert torch.allclose(approximate_design(F, 'I', B=B, tol=1e-12)['weights'], optimum, atol=1e-10, rtol=0)


def test_warm_quadratic_optimum():
    x = torch.tensor([-1., 0., 1.], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), 1)
    w = x.new_full((3,), 1/3)
    result = approximate_design(F, initial_weights=w)
    assert result['iterations'] <= 1 and result['efficiency_bound'] >= 1 - 1e-9
    assert torch.equal(w, x.new_full((3,), 1/3))
    assert result['weights'].data_ptr() != w.data_ptr()


def test_negative_initial_weight():
    F, _, _ = square_problem()
    with pytest.raises(ValueError, match='initial_weights'):
        approximate_design(F, initial_weights=F.new_tensor([-.1, .5, .6]))


@pytest.mark.parametrize('criterion,weights', [('D', [1/3]*3), ('A', [.25, .5, .25])])
def test_grid_closed_form_and_fraction_certificate(criterion, weights):
    x = torch.linspace(-1, 1, 101, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), 1)
    expected = x.new_zeros(101)
    expected[[0, 50, 100]] = x.new_tensor(weights)
    assert torch.allclose(approximate_design(F, criterion, tol=1e-12)['weights'], expected, atol=1e-10, rtol=0)
    rows = [[Q(1), Q(x), Q(x*x)] for x in (-1, 0, 1)]
    w = [Q(1, 3)]*3 if criterion == 'D' else [Q(1, 4), Q(1, 2), Q(1, 4)]
    M = [[sum(w[k]*rows[k][i]*rows[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    aug = [r + [Q(i == j) for j in range(3)] for i, r in enumerate(M)]
    for k in range(3):
        pivot = aug[k][k]
        aug[k] = [v/pivot for v in aug[k]]
        for i in range(3):
            if i != k:
                scale = aug[i][k]
                aug[i] = [a-scale*b for a, b in zip(aug[i], aug[k])]
    inverse = [r[3:] for r in aug]
    sensitivities = []
    for k in range(101):
        x = Q(-1) + Q(k, 50)
        f = [Q(1), x, x*x]
        v = [sum(row[j]*f[j] for j in range(3)) for row in inverse]
        sensitivities.append(sum(v[j]*f[j] for j in range(3)) if criterion == 'D' else sum(a*a for a in v))
    tau = Q(3) if criterion == 'D' else sum(inverse[i][i] for i in range(3))
    assert max(sensitivities) == tau


@pytest.mark.parametrize('steps', [0, 1, 2])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_partial_iteration_certificate_direction(steps, device):
    F, B, optimum = square_problem()
    F, B, optimum = F.to(device), B.to(device), optimum.to(device)
    result = approximate_design(F, 'I', B=B, max_iter=steps)
    phi = lambda w: torch.trace(B @ torch.linalg.inv(F.mT @ (w[:, None]*F))).item()
    efficiency = phi(optimum) / phi(result['weights'])
    assert result['iterations'] == steps
    assert result['efficiency_bound'] <= efficiency + 1e-12 <= 1 + 1e-12


@pytest.mark.parametrize('problem,device', [(p, 'cpu') for p in ('P1', 'P2', 'P3', 'P4')] + [
    pytest.param('P2', 'cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_frozen_r(problem, device):
    root = Path(__file__).resolve().parents[1] / 'reports/w21-optimaldesign-refs'
    reference = json.loads((root/'r.json').read_text())[problem]
    with (root/'Fx.csv').open(newline='') as stream:
        F = torch.tensor([json.loads(r['features']) for r in csv.DictReader(stream) if r['problem'] == problem], dtype=torch.float64)
    criterion = reference['criterion']
    B = F.mT @ F / len(F)
    X, moment = F.to(device), B.to(device)
    r = approximate_design(X, criterion, **({'B': moment} if criterion == 'I' else {}))
    M = weighted_information(X, r['weights'])
    score = lambda M: d_optimality(M) if criterion == 'D' else a_optimality(M) if criterion == 'A' else i_optimality(M, moment)
    oracle = score(weighted_information(X, X.new_tensor(reference['weights'])))
    efficiency = ((score(M)-oracle)/F.shape[1]).exp() if criterion == 'D' else oracle/score(M)
    assert efficiency >= 1-1e-8
    assert r['efficiency_bound'] >= 1-1e-9
    torch.testing.assert_close(r['value'], score(M), rtol=1e-12, atol=1e-12)


def test_rounding_frozen_r_epsilon():
    root = Path(__file__).resolve().parents[1] / 'reports/w21-optimaldesign-rounding'
    report = json.loads((root/'results.json').read_text())
    with (root/'weights.csv').open(newline='') as stream:
        weights = {(r['id'], int(r['n'])): [Q(str(v)).limit_denominator() for v in json.loads(r['weights'])]
                   for r in csv.DictReader(stream)}
    compared = 0
    for row in report['rows']:
        if row['status'] != 'PASS':
            continue
        n = row['n']
        w = weights[row['id'], n]
        epsilon = min(Q(c, n)/v for c, v in zip(row['R_counts'], w) if v)
        assert sum(row['R_counts']) == n
        assert epsilon == Q(row['brute_force_epsilon'])
        result = efficient_rounding(torch.tensor([float(v) for v in w], dtype=torch.float64), n)
        assert abs(result['epsilon'] - float(epsilon)) <= 1e-12
        compared += 1
    assert compared == report['passed']


def test_cubic_d_closed_form_and_fraction_certificate():
    # Guest (1958): D-optimal cubic on [-1, 1] puts 1/4 on ±1 and ±1/sqrt(5); x² = 1/5 keeps M rational.
    x = torch.cat((torch.linspace(-1, 1, 101, dtype=torch.float64),
                   torch.tensor([-5**-.5, 5**-.5], dtype=torch.float64)))
    F = torch.stack([x**k for k in range(4)], 1)
    result = approximate_design(F, 'D', tol=1e-12)
    expected = x.new_zeros(103)
    expected[[0, 100, 101, 102]] = .25
    assert torch.allclose(result['weights'], expected, atol=1e-6, rtol=0)
    assert result['efficiency_bound'] >= 1 - 1e-12
    assert abs(float(result['value']) - math.log(Q(16, 3125))) <= 1e-10
    moments = [Q(1), Q(0), Q(3, 5), Q(0), Q(13, 25), Q(0), Q(63, 125)]
    aug = [[moments[i+j] for j in range(4)] + [Q(i == j) for j in range(4)] for i in range(4)]
    for k in range(4):
        pivot = aug[k][k]
        aug[k] = [v/pivot for v in aug[k]]
        for i in range(4):
            if i != k:
                scale = aug[i][k]
                aug[i] = [a-scale*b for a, b in zip(aug[i], aug[k])]
    inverse = [r[4:] for r in aug]
    assert all(inverse[i][j] == 0 for i in range(4) for j in range(4) if (i+j) % 2)
    d = lambda x: sum(inverse[i][j]*x**(i+j) for i in range(4) for j in range(4))
    assert max(d(Q(-1) + Q(k, 50)) for k in range(101)) == d(Q(1)) == 4
    assert sum(inverse[i][j]*Q(1, 5)**((i+j)//2) for i in range(4) for j in range(4)) == 4
