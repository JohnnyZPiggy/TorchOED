import itertools
import pytest
import torch

from oracle_exchange import determinant
from torchoed import (efficient_rounding, exact_information, fedorov_exchange,
                      full_factorial, round_and_polish)


def test_exact_replicated_composition():
    F = torch.tensor([[1, -1], [1, 0], [1, 1]], dtype=torch.float64)
    w = F.new_full((3,), 1/3)
    original_F, original_w = F.clone(), w.clone()
    initial = efficient_rounding(w, 6)
    assert initial['counts'].tolist() == [2, 2, 2]
    assert determinant(F.tolist(), initial['ids'].tolist()) == 24
    optimum = max(determinant(F.tolist(), [0]*a+[1]*b+[2]*(6-a-b))
                  for a in range(7) for b in range(7-a))
    result = round_and_polish(F, w, 6)
    assert result['counts'].tolist() == [3, 0, 3]
    assert determinant(F.tolist(), result['ids'].tolist()) == optimum == 36
    assert result['epsilon'] == 1 and abs(result['input_efficiency_bound']-.8) < 1e-14
    assert abs(result['efficiency_bound']**2-24/25) < 1e-12
    assert torch.equal(F, original_F) and torch.equal(w, original_w)
    stopped = round_and_polish(F, w, 6, max_iter=0)
    assert stopped['counts'].tolist() == [2, 2, 2]
    assert abs(stopped['efficiency_bound']-.8) < 1e-14


def test_repeated_n_equals_m_can_improve():
    F = torch.tensor([[1, -1], [1, 0], [1, 1]], dtype=torch.float64)
    ids = torch.tensor([0, 0, 1])
    result = fedorov_exchange(F, ids, allow_repeats=True)
    optimum = max(determinant(F.tolist(), list(t)) for t in itertools.product(range(3), repeat=3))
    assert determinant(F.tolist(), result['ids'].tolist()) == optimum == 8
    assert result['accepted_swaps'] > 0 and ids.tolist() == [0, 0, 1]


def test_full_factorial_main_effects():
    X = full_factorial([2, 2, 2]).double()*2-1
    F = torch.cat((torch.ones(8, 1, dtype=torch.float64), X), 1)
    result = round_and_polish(F, F.new_full((8,), 1/8), 8)
    assert determinant(F.tolist(), result['ids'].tolist()) == 4096
    assert result['counts'].tolist() == [1]*8
    assert abs(result['efficiency_bound']-1) < 1e-12


@pytest.mark.parametrize('seed', range(10))
def test_fixed_seed_nonworsening(seed):
    F = torch.randn(6, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    w = F.new_full((6,), 1/6)
    initial = efficient_rounding(w, 8)
    result = round_and_polish(F, w, 8)
    before = torch.linalg.slogdet(exact_information(F, initial['ids'], allow_repeats=True)).logabsdet
    after = torch.linalg.slogdet(exact_information(F, result['ids'], allow_repeats=True)).logabsdet
    assert after >= before-1e-12
    assert sum(result['counts']).item() == 8 and result['efficiency_bound'] <= 1
