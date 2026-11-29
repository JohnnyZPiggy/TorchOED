import csv
import json
from fractions import Fraction as Q
from pathlib import Path

import pytest
import torch

from torchoed import (approximate_design, a_optimality, d_optimality,
                      i_optimality, weighted_information)


def square_problem():
    g = torch.Generator().manual_seed(676)
    F = torch.randint(-3, 4, (3, 3), generator=g).double()
    B = torch.tensor([[2., 1., 0.], [1., 3., 1.], [0., 1., 4.]], dtype=torch.float64)
    inv = torch.linalg.inv(F)
    root = (inv.mT @ B @ inv).diagonal().sqrt()
    return F, B, root / root.sum()


def test_square_closed_forms():
    F, B, optimum = square_problem()
    assert torch.allclose(approximate_design(F)['weights'], F.new_full((3,), 1/3), atol=1e-10, rtol=0)
    assert torch.allclose(approximate_design(F, 'I', B=B, tol=1e-12)['weights'], optimum, atol=1e-10, rtol=0)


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
def test_partial_iteration_certificate_direction(steps):
    F, B, optimum = square_problem()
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
