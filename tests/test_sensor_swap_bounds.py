import math

import pytest
import torch

import torchoed


def _dense_psi(U: torch.Tensor, w: torch.Tensor, sigma: float) -> float:
    n = U.shape[0]
    A = torch.eye(n, dtype=torch.float64) + (1.0 / (sigma * sigma)) * (U * w.unsqueeze(0)) @ U.T
    return float(torch.linalg.slogdet(A).logabsdet)


def _random_instances():
    sizes = (0, 1, 3)
    out = []
    for i in range(20):
        g = torch.Generator().manual_seed(33800 + i)
        n = int(torch.randint(5, 41, (1,), generator=g))
        m = int(torch.randint(8, 61, (1,), generator=g))
        sigma = 0.1 if i % 2 == 0 else 1.0
        U = torch.randn((n, m), generator=g, dtype=torch.float64)
        perm = torch.randperm(m, generator=g)
        r_rem = sizes[i % 3]
        r_add = sizes[(i // 3) % 3]
        rem = perm[:r_rem]
        add = perm[r_rem:r_rem + r_add]
        w = torch.zeros(m, dtype=torch.float64)
        k_on = max(r_rem + 1, min(m - r_add, int(torch.randint(1, m - r_add + 1, (1,), generator=g))))
        on_idx = torch.cat((rem, perm[r_rem + r_add:r_rem + r_add + (k_on - r_rem)]))
        if i % 2 == 0:
            w[on_idx] = 1.0
        else:
            w[on_idx] = 0.2 + 0.8 * torch.rand(on_idx.numel(), generator=g, dtype=torch.float64)
        w[add] = 0.0
        w_new = w.clone()
        w_new[rem] = 0.0
        w_new[add] = 1.0
        truth = _dense_psi(U, w_new, sigma) - _dense_psi(U, w, sigma)
        out.append((U, w, rem, add, sigma, truth))
    return out


def test_sensor_swap_bounds_containment():
    for U, w, rem, add, sigma, truth in _random_instances():
        for cg_tol in (1e-2, 1e-6):
            res = torchoed.sensor_swap_bounds(U, w, rem, add, sigma=sigma, cg_tol=cg_tol)
            assert res["lower"] - 1e-10 <= truth <= res["upper"] + 1e-10


def test_sensor_swap_bounds_tightness():
    for U, w, rem, add, sigma, _ in _random_instances():
        res = torchoed.sensor_swap_bounds(U, w, rem, add, sigma=sigma, cg_tol=1e-12)
        assert res["upper"] - res["lower"] <= 1e-8


def test_sensor_swap_bounds_338d_oracle():
    U = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    w = torch.tensor([1.0, 0.0], dtype=torch.float64)
    res = torchoed.sensor_swap_bounds(U, w, torch.tensor([0]), torch.tensor([1]), sigma=1.0)
    expected = math.log(5.0 / 2.0)
    assert abs(res["lower"] - expected) <= 1e-12
    assert abs(res["upper"] - expected) <= 1e-12


def test_sensor_swap_bounds_validation():
    U = torch.eye(3, dtype=torch.float64)
    w = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)
    with pytest.raises(ValueError):
        torchoed.sensor_swap_bounds(U, w, torch.tensor([0]), torch.tensor([0]))
    with pytest.raises(ValueError):
        torchoed.sensor_swap_bounds(U, w, torch.tensor([0]), torch.tensor([1]))
