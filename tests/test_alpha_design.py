from itertools import product

import pytest
import torch

from torchoed import alpha_design, block_design_diagnostics


@pytest.mark.parametrize(
    "v,k,r,alpha,blocks,eigs,a_eff,upper",
    [
        (
            6, 3, 2,
            [[0, 0], [0, 0], [0, 1]],
            [[0, 2, 4], [1, 3, 5], [0, 2, 5], [1, 3, 4]],
            [1 / 3, 2 / 3, 1.0, 1.0, 1.0],
            2 / 3, 4 / 5,
        ),
        (
            12, 4, 3,
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 2, 2]],
            [
                [0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11],
                [0, 3, 7, 11], [1, 4, 8, 9], [2, 5, 6, 10],
                [0, 4, 6, 11], [1, 5, 7, 9], [2, 3, 8, 10],
            ],
            [0.5] * 2 + [0.75] * 4 + [1.0] * 5,
            33 / 43, 9 / 11,
        ),
        (
            20, 4, 2,
            [[0, 0], [0, 1], [0, 2], [0, 3]],
            [
                [0, 5, 10, 15], [1, 6, 11, 16], [2, 7, 12, 17], [3, 8, 13, 18], [4, 9, 14, 19],
                [0, 6, 12, 18], [1, 7, 13, 19], [2, 8, 14, 15], [3, 9, 10, 16], [4, 5, 11, 17],
            ],
            [3 / 8] * 4 + [5 / 8] * 4 + [1.0] * 11,
            285 / 421, 15 / 19,
        ),
    ],
)
def test_alpha_design_exact_oracles(v, k, r, alpha, blocks, eigs, a_eff, upper):
    res = alpha_design(v, k, r, alpha=torch.tensor(alpha, dtype=torch.int64))
    assert res["blocks"].tolist() == blocks
    assert res["A_efficiency"] == pytest.approx(a_eff, abs=1e-12)
    assert torch.allclose(res["efficiency_factors"], torch.tensor(eigs, dtype=torch.float64), atol=1e-12, rtol=0.0)
    assert res["upper_bound"] == pytest.approx(upper, abs=1e-15)
    assert res["iterations"] == 0


def test_alpha_design_dft_matches_dense():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        s = int(torch.randint(2, 6, (1,), generator=g).item())
        k = int(torch.randint(2, 5, (1,), generator=g).item())
        r = int(torch.randint(2, 5, (1,), generator=g).item())
        v = s * k
        arr = torch.randint(0, s, (k, r), dtype=torch.int64, generator=g)
        res = alpha_design(v, k, r, alpha=arr)
        dense = block_design_diagnostics(res["blocks"], v)
        assert torch.allclose(res["efficiency_factors"], dense["efficiency_factors"], atol=1e-10, rtol=0.0)
        assert res["A_efficiency"] == pytest.approx(dense["A_efficiency"], abs=1e-10)


@pytest.mark.parametrize("v,k,r", [(6, 3, 2), (20, 4, 2)])
def test_alpha_design_search_matches_enumeration(v, k, r):
    s = v // k
    best = 0.0
    for free in product(range(s), repeat=(k - 1) * (r - 1)):
        arr = torch.zeros((k, r), dtype=torch.int64)
        arr[1:, 1:] = torch.tensor(free, dtype=torch.int64).reshape(k - 1, r - 1)
        blocks = alpha_design(v, k, r, alpha=arr)["blocks"]
        eff = block_design_diagnostics(blocks, v)["A_efficiency"]
        assert eff <= float(v * (k - 1)) / float(k * (v - 1)) + 1e-12
        best = max(best, eff)
    res = alpha_design(v, k, r, generator=torch.Generator().manual_seed(0))
    assert res["A_efficiency"] == pytest.approx(best, abs=1e-12)


def test_alpha_design_invalid_arguments():
    with pytest.raises(ValueError):
        alpha_design(7, 3, 2)
    with pytest.raises(ValueError):
        alpha_design(6, 3, 1)
    with pytest.raises(ValueError):
        alpha_design(6, 3, 2, alpha=torch.tensor([[0, 0], [0, 0], [0, 2]], dtype=torch.int64))
