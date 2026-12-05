from fractions import Fraction as Q
from math import sqrt

import pytest
import torch

from torchoed import maximin_rounding


# P3_GATE section 165 exact Fraction table; no production-derived expectations.
V, U = (0, Q(1, 2), Q(1, 4), Q(1, 4)), (Q(1, 3), Q(1, 3), Q(1, 6), Q(1, 6))
CASES = [
    (V, 4, (0, 2, 1, 1), 1, (1, 1), (1, Q(3, 4)), (1, Q(3, 4)), (1, Q(3, 4))),
    (V, 6, (0, 2, 2, 2), Q(2, 3), (sqrt(Q(8, 9)), Q(4, 5)), (1, Q(3, 4)),
     (Q(2, 3), Q(5, 12)), (sqrt(Q(8, 9)), Q(3, 5))),
    (U, 4, (1, 1, 1, 1), Q(3, 4), (sqrt(Q(15, 16)), Q(5, 6)), (Q(2, 3), Q(4, 9)),
     (Q(1, 2), Q(3, 10)), (sqrt(15)/6, Q(10, 27))),
    (U, 6, (2, 2, 1, 1), 1, (1, 1), (Q(2, 3), Q(4, 9)),
     (Q(2, 3), Q(4, 9)), (Q(2, 3), Q(4, 9))),
]


@pytest.mark.parametrize('criterion,j', [('D', 0), ('A', 1)])
@pytest.mark.parametrize('weights,n,counts,epsilon,r,before,direct,combined', CASES)
def test_exact_rounding_table(criterion, j, weights, n, counts, epsilon, r, before, direct, combined):
    F = torch.tensor([[[1, 0], [0, 1], [2, 0], [0, 0]],
                      [[1, 0], [0, 1], [0, 0], [2, 0]]], dtype=torch.float64)
    out = maximin_rounding(F, F.new_tensor([float(v) for v in weights]), n, criterion)
    assert torch.equal(out['counts'], torch.tensor(counts))
    assert out['epsilon'] == pytest.approx(float(epsilon), rel=0, abs=1e-15)
    assert out['r'] == pytest.approx(float(r[j]), rel=1e-12, abs=0)
    for key, expected in zip(('ratio_bound_weights', 'ratio_bound_direct', 'ratio_bound'), (before, direct, combined)):
        exact = float(expected[j])
        assert exact*(1-1e-8) <= out[key] <= exact+1e-12
    print('table', 'v' if weights == V else 'u', n, criterion, out['ratio_bound'], 'expected', float(combined[j]))
