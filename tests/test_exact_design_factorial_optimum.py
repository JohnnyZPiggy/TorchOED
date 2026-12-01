import itertools
import math

import pytest
import torch

from torchoed import d_optimal_design


def _two_cubed_main_effects() -> torch.Tensor:
    rows = [[1.0, *pt] for pt in itertools.product((-1.0, 1.0), repeat=3)]
    return torch.tensor(rows, dtype=torch.float64)


@pytest.mark.parametrize("seed", range(5))
def test_exact_d_optimal_2cubed_full_factorial_reaches_hadamard_bound(seed):
    F = _two_cubed_main_effects()
    res = d_optimal_design(F, 8, generator=torch.Generator().manual_seed(seed))
    X = F[res["ids"]]
    det = torch.linalg.det(X.T @ X).item()
    assert math.isclose(det, 4096.0, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(res["objective"], math.log(4096.0), rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_exact_d_optimal_2cubed_half_fraction_reaches_hadamard_bound(seed):
    F = _two_cubed_main_effects()
    res = d_optimal_design(F, 4, generator=torch.Generator().manual_seed(seed))
    X = F[res["ids"]]
    det = torch.linalg.det(X.T @ X).item()
    assert math.isclose(det, 256.0, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(res["objective"], math.log(256.0), rel_tol=1e-12, abs_tol=1e-12)
