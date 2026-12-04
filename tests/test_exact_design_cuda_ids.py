import math

import pytest
import torch
from torchoed import optimal_design, polynomial_features


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("criterion", ["A", "I"])
def test_cpu_generator_start_ids_match_cpu(criterion):
    C = torch.cartesian_prod(*[torch.tensor([-1., 0., 1.], dtype=torch.float64)]*2)
    F = polynomial_features(C, 2)
    cpu = optimal_design(F, 8, criterion=criterion,
                         generator=torch.Generator().manual_seed(0))
    gpu = optimal_design(F.cuda(), 8, criterion=criterion,
                         generator=torch.Generator().manual_seed(0))
    assert gpu["ids"].cpu().tolist() == cpu["ids"].tolist()
    assert math.isclose(gpu["objective"], cpu["objective"], rel_tol=1e-10, abs_tol=0)
