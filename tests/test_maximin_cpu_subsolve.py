import pytest
import torch

from torchoed import maximin_design


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_maximin_cuda_cpu_subsolve_matches_cpu():
    x = torch.linspace(0.0, 1.0, 5_001, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, 8, dtype=torch.float64)[:, None]
    e = torch.exp(-b * x[None, :])
    F_cpu = torch.stack((e, -x[None, :] * e), dim=-1)
    F_cuda = F_cpu.cuda()

    res_cpu = maximin_design(F_cpu, "D", method="interior")
    res_cuda = maximin_design(F_cuda, "D", method="interior")

    assert res_cpu["reason"] == "certified"
    assert res_cuda["reason"] == "certified"
    assert res_cuda["weights"].device == F_cuda.device
    # CUDA and CPU certificate scans round differently; both are certified at tol = 1e-6 (#2112).
    assert abs(float(res_cuda["ratio_bound"]) - float(res_cpu["ratio_bound"])) <= 1e-7
