import itertools

import pytest
import torch

from torchoed import choice_design, choice_error


C_SQUARE = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)


@pytest.mark.parametrize(
    ("beta_vals", "criterion", "expected"),
    [([0.0, 0.0], "D", 0.5), ([0.0, 0.0], "A", 1.0), ([0.5, -0.5], "D", 0.771540317407622), ([0.5, -0.5], "A", 1.690548922770908)],
)
def test_choice_design_enumeration_oracle(beta_vals, criterion, expected):
    beta = torch.tensor(beta_vals, dtype=torch.float64)
    pairs = list(itertools.permutations(range(4), 2))
    enum_min = min(
        choice_error(C_SQUARE[torch.tensor([s1, s2], dtype=torch.int64)], beta, criterion)
        for s1, s2 in itertools.product(pairs, repeat=2)
    )
    assert abs(enum_min - expected) <= 1e-12 * expected

    res = choice_design(C_SQUARE, 2, 2, beta, criterion, restarts=5, generator=torch.Generator().manual_seed(0))
    assert abs(res["error"] - enum_min) <= 1e-12 * enum_min
    assert abs(res["error"] - expected) <= 1e-12 * expected


def test_choice_design_local_optimality():
    g = torch.Generator().manual_seed(42)
    C = torch.randn(12, 3, generator=g, dtype=torch.float64)
    beta = torch.randn(3, generator=g, dtype=torch.float64)
    res = choice_design(C, 4, 3, beta, "D", restarts=5, generator=torch.Generator().manual_seed(0))

    ids = res["ids"]
    assert res["converged"] is True
    assert torch.equal(res["X"], C[ids])
    for s in range(4):
        assert len(set(ids[s].tolist())) == 3
        for j in range(3):
            in_set = set(ids[s].tolist())
            for c in range(12):
                if c in in_set:
                    continue
                trial = ids.clone()
                trial[s, j] = c
                assert choice_error(C[trial], beta, "D") >= res["error"] * (1.0 - 1e-12)


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_choice_design_bayesian_path(criterion):
    g = torch.Generator().manual_seed(7)
    draws = torch.randn(3, 2, generator=g, dtype=torch.float64)
    res = choice_design(C_SQUARE, 2, 2, draws, criterion, restarts=3, generator=torch.Generator().manual_seed(0))
    ref = choice_error(res["X"], draws, criterion)
    assert abs(res["error"] - ref) <= 1e-14 * ref


def test_choice_design_invalid_arguments():
    beta = torch.zeros(2, dtype=torch.float64)
    bad = [
        (C_SQUARE.to(torch.float32), 2, 2, beta, "D", {}),
        (C_SQUARE, 2, 1, beta, "D", {}),
        (C_SQUARE[:2], 2, 3, beta, "D", {}),
        (C_SQUARE, 2, 2, beta, "I", {}),
        (C_SQUARE, 2, 2, beta, "D", {"restarts": 0}),
    ]
    for C, n_sets, n_alts, b, crit, kw in bad:
        with pytest.raises(ValueError):
            choice_design(C, n_sets, n_alts, b, crit, **kw)
