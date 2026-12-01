from fractions import Fraction
import math
import random

import torch

from torchoed import exact_information


def _random_full_rank_matrices(count: int = 10, seed: int = 0) -> list[list[list[int]]]:
    rng = random.Random(seed)
    mats: list[list[list[int]]] = []
    while len(mats) < count:
        n = rng.randint(4, 8)
        p = rng.randint(2, 4)
        rows = [[rng.choice((-1, 0, 1)) for _ in range(p)] for _ in range(n)]
        if int(torch.linalg.matrix_rank(torch.tensor(rows, dtype=torch.float64)).item()) == p:
            mats.append(rows)
    return mats


def _fraction_gram(rows: list[list[int]]) -> list[list[Fraction]]:
    p = len(rows[0])
    return [
        [sum(Fraction(r[i]) * Fraction(r[j]) for r in rows) for j in range(p)]
        for i in range(p)
    ]


def test_exact_information_matches_fraction_gram_symmetry_and_row_permutation():
    rng = random.Random(0)
    for rows in _random_full_rank_matrices(10, seed=0):
        n, p = len(rows), len(rows[0])
        F = torch.tensor(rows, dtype=torch.float64)
        ids = torch.arange(n, dtype=torch.int64)
        ref = _fraction_gram(rows)

        M = exact_information(F, ids, normalized=False)
        M_norm = exact_information(F, ids, normalized=True)
        assert torch.equal(M, M.T)
        assert torch.equal(M_norm, M_norm.T)

        for i in range(p):
            for j in range(p):
                assert Fraction(M[i, j].item()) == ref[i][j]
                assert math.isclose(M_norm[i, j].item(), float(ref[i][j] / n), rel_tol=1e-15, abs_tol=1e-15)

        perm = list(range(n))
        rng.shuffle(perm)
        perm_ids = torch.tensor(perm, dtype=torch.int64)
        assert torch.equal(exact_information(F, perm_ids, normalized=False), M)
        assert torch.allclose(exact_information(F, perm_ids, normalized=True), M_norm, rtol=0.0, atol=1e-15)
