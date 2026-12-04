import math

import pytest
import torch
from torchoed import optimal_design, polynomial_features


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("criterion,mode", [("A", "plain"), ("I", "plain"),
                                         ("A", "blocks"), ("A", "split")])
def test_cpu_generator_start_ids_match_cpu(criterion, mode):
    C = torch.cartesian_prod(torch.tensor([-1., 0., 1.], dtype=torch.float64),
                             torch.tensor([-1., -1/3, 1/3, 1.], dtype=torch.float64))
    F = polynomial_features(C, 2)
    if mode == "blocks":
        F = F[:, 1:]
    options = {"blocks": [4, 4]} if mode == "blocks" else (
        {"whole_plots": [2]*4, "hard": C[:, 0].long()} if mode == "split" else {})
    cpu = optimal_design(F, 8, criterion=criterion,
                         generator=torch.Generator().manual_seed(0), **options)
    gpu_options = {k: v.cuda() if isinstance(v, torch.Tensor) else v
                   for k, v in options.items()}
    gpu = optimal_design(F.cuda(), 8, criterion=criterion,
                         generator=torch.Generator().manual_seed(0), **gpu_options)
    assert gpu["ids"].cpu().tolist() == cpu["ids"].tolist()
    assert math.isclose(gpu["objective"], cpu["objective"], rel_tol=1e-10, abs_tol=0)
