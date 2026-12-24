import pytest
import torch

from torchoed import approximate_design
from torchoed.criteria import a_optimality, d_optimality
from torchoed.information import weighted_information
from torchoed.solvers.maximin import _maximin_locals


def _exp_decay_F(K: int, m: int) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)
    eb = torch.exp(-b[:, None] * x[None, :])
    return torch.stack((eb, -x[None, :] * eb), dim=-1)


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_maximin_locals_cpu_matches_cold_oracle(criterion):
    F = _exp_decay_F(K=4, m=5_001)
    tol, max_iter = 1e-9, 100_000
    local, bounds = _maximin_locals(F, criterion, None, tol, max_iter)
    assert bool((bounds >= 1.0 - tol).all())
    for j, X in enumerate(F):
        cold = approximate_design(X, criterion, tol=tol, max_iter=max_iter)
        Q = weighted_information(X, cold["weights"], max_elements=max(1_000_000, X.numel()))
        ref = d_optimality(Q) if criterion == "D" else -a_optimality(Q)
        assert local[j].item() == pytest.approx(ref.item(), rel=1e-9)


def _exp_decay_F3(K: int, m: int) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)
    eb = torch.exp(-b[:, None] * x[None, :])
    return torch.stack((eb, -x[None, :] * eb, (x[None, :] ** 2) * eb), dim=-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_maximin_locals_cuda_a_runs_on_cpu_and_returns_cuda():
    F_cpu = _exp_decay_F3(K=3, m=3_000)
    F_cuda = F_cpu.cuda()
    tol, max_iter = 1e-9, 100_000
    local_ref, bounds_ref, supp_ref = _maximin_locals(F_cpu, "A", None, tol, max_iter, return_support=True)
    local, bounds, supp = _maximin_locals(F_cuda, "A", None, tol, max_iter, return_support=True)
    assert local.device.type == "cuda"
    assert bounds.device.type == "cuda"
    assert supp.device.type == "cuda"
    assert local.dtype == local_ref.dtype
    assert bounds.dtype == bounds_ref.dtype
    torch.testing.assert_close(local.cpu(), local_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(bounds.cpu(), bounds_ref, rtol=1e-12, atol=1e-12)
    assert torch.equal(supp.cpu(), supp_ref)
