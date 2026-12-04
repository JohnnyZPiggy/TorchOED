import math
import importlib

import pytest
import torch
from torchoed import optimal_design


@pytest.fixture
def screened_features():
    # Fixed 14x3 fixture: A enters removal tiles; I enters prefix tiles (n=6).
    return torch.randn(14, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(145))


def test_cpu_screened_paths(monkeypatch, screened_features):
    search = importlib.import_module('torchoed.d_optimal_design')
    calls = set()
    for name in ('_linear_removal_tiles', '_linear_prefix_tiles'):
        original = getattr(search, name)
        def record(*args, _name=name, _original=original, **kwargs):
            calls.add(_name)
            yield from _original(*args, **kwargs)
        monkeypatch.setattr(search, name, record)
    for criterion in ('A', 'I'):
        optimal_design(screened_features, 6, criterion=criterion, restarts=1,
                       max_elements=10000, generator=torch.Generator().manual_seed(0))
    assert calls == {'_linear_removal_tiles', '_linear_prefix_tiles'}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("criterion", ["A", "I"])
def test_cpu_generator_start_ids_match_cpu(criterion, screened_features):
    F = screened_features
    cpu = optimal_design(F, 6, criterion=criterion, restarts=1, max_elements=10000,
                         generator=torch.Generator().manual_seed(0))
    gpu = optimal_design(F.cuda(), 6, criterion=criterion, restarts=1, max_elements=10000,
                         generator=torch.Generator().manual_seed(0))
    assert gpu["ids"].cpu().tolist() == cpu["ids"].tolist()
    assert math.isclose(gpu["objective"], cpu["objective"], rel_tol=1e-10, abs_tol=0)
