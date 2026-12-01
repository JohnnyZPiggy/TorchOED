from itertools import product
import math

import torch

from torchoed import a_optimality, d_optimality, exact_information


def test_factorial_main_effects_d_and_a_closed_forms():
    # 2^k full factorial in ±1 with intercept: X'X = n I_p, p = k + 1, n = 2^k.
    for k in (2, 3, 4):
        F = torch.tensor([(1, *x) for x in product((-1, 1), repeat=k)], dtype=torch.float64)
        n, p = F.shape
        ids = torch.arange(n)
        M = exact_information(F, ids)
        assert torch.equal(M, n * torch.eye(p, dtype=torch.float64))
        assert abs(float(d_optimality(M)) - p * math.log(n)) <= 1e-12
        assert abs(float(a_optimality(M)) + p / n) <= 1e-12
        Mn = exact_information(F, ids, normalized=True)
        assert abs(float(d_optimality(Mn))) <= 1e-12
        assert abs(float(a_optimality(Mn)) + p) <= 1e-12
