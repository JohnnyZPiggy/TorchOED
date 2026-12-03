"""Tests for Williams crossover designs and carryover counts."""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from torchoed.crossover import carryover_counts, williams_design


def test_williams_exact_arrays() -> None:
    w4 = williams_design(4)
    assert w4.dtype == torch.int64
    assert w4.tolist() == [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]

    w3 = williams_design(3)
    assert w3.dtype == torch.int64
    assert w3.tolist() == [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
        [0, 2, 1],
        [1, 0, 2],
    ]


def test_williams_balance_and_carryover_oracle() -> None:
    for t in range(2, 10):
        design = williams_design(t)
        expected_rows = t if t % 2 == 0 else 2 * t
        assert design.shape == (expected_rows, t)

        expected_col_count = expected_rows // t
        for col in range(t):
            counts = torch.bincount(design[:, col], minlength=t)
            assert torch.equal(counts, torch.full((t,), expected_col_count, dtype=torch.int64))

        counter: Counter[tuple[int, int]] = Counter()
        for row in design.tolist():
            for a, c in zip(row[:-1], row[1:]):
                counter[(a, c)] += 1
        oracle = torch.zeros((t, t), dtype=torch.int64)
        for (a, c), n in counter.items():
            oracle[a, c] = n

        got = carryover_counts(design, t)
        assert got.dtype == torch.int64
        assert torch.equal(got, oracle)
        assert torch.equal(torch.diag(got), torch.zeros(t, dtype=torch.int64))
        off_val = 1 if t % 2 == 0 else 2
        off_mask = ~torch.eye(t, dtype=torch.bool)
        assert bool((got[off_mask] == off_val).all())


def test_crossover_validation() -> None:
    with pytest.raises(ValueError):
        williams_design(1)
    with pytest.raises(ValueError):
        williams_design(True)
    with pytest.raises(ValueError):
        carryover_counts(torch.tensor([[0, 3]], dtype=torch.int64), 3)
