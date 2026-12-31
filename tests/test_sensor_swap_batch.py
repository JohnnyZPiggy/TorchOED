import math
import pytest
import torch
from torchoed import sensor_swap_bounds_batch
from torchoed.solvers.sensor import _bracket_348


def _exact_swap_diffs(U: torch.Tensor, w: torch.Tensor, remove: torch.Tensor, add: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    inv_s2, eye = 1.0 / (sigma * sigma), torch.eye(U.shape[0], dtype=torch.float64)
    psi0 = float(torch.linalg.slogdet(eye + inv_s2 * (U * w) @ U.T).logabsdet)
    out = []
    for r_row, a_row in zip(remove, add):
        w1 = w.clone()
        w1[r_row], w1[a_row] = 0.0, 1.0
        out.append(float(torch.linalg.slogdet(eye + inv_s2 * (U * w1) @ U.T).logabsdet) - psi0)
    return torch.tensor(out, dtype=torch.float64)


def test_t1_dense_containment():
    g = torch.Generator().manual_seed(2591)
    U, w = torch.randn((30, 60), generator=g, dtype=torch.float64), torch.zeros(60, dtype=torch.float64)
    w[:10] = 1.0
    rem = torch.stack([torch.randperm(10, generator=g)[:2] for _ in range(8)])
    add = torch.stack([10 + torch.randperm(50, generator=g)[:2] for _ in range(8)])
    truth = _exact_swap_diffs(U, w, rem, add)

    res = sensor_swap_bounds_batch(U, w, rem, add, sigma=1.0, cg_tol=1e-12)
    assert bool(res["certified"].all())
    for j in range(8):
        t = float(truth[j])
        tol = 1e-9 * max(1.0, abs(t))
        assert float(res["lower"][j]) - tol <= t <= float(res["upper"][j]) + tol
        assert float(res["upper"][j] - res["lower"][j]) <= 1e-8

    res_early = sensor_swap_bounds_batch(U, w, rem, add, sigma=1.0, cg_tol=1e-2, cg_max_iter=3)
    for j in range(8):
        if bool(res_early["certified"][j]):
            t = float(truth[j])
            tol = 1e-9 * max(1.0, abs(t))
            assert float(res_early["lower"][j]) - tol <= t <= float(res_early["upper"][j]) + tol


def test_t2_exact_rank_preconditioner():
    g = torch.Generator().manual_seed(2592)
    U, w = torch.randn((200, 40), generator=g, dtype=torch.float64), torch.zeros(40, dtype=torch.float64)
    w[:10] = 1.0
    rem = torch.stack([torch.randperm(10, generator=g)[:2] for _ in range(6)])
    add = torch.stack([10 + torch.randperm(30, generator=g)[:2] for _ in range(6)])
    truth = _exact_swap_diffs(U, w, rem, add)

    r0 = sensor_swap_bounds_batch(U, w, rem, add, cg_tol=1e-10, precond_rank=0)
    rp = sensor_swap_bounds_batch(U, w, rem, add, cg_tol=1e-10, precond_rank=10, generator=torch.Generator().manual_seed(7010))
    assert rp["cg_iterations"] <= 3 and bool(rp["certified"].all())
    for j in range(6):
        t = float(truth[j])
        tol = 1e-9 * max(1.0, abs(t))
        assert float(rp["lower"][j]) - tol <= t <= float(rp["upper"][j]) + tol
    assert float((rp["lower"] - r0["lower"]).abs().max()) <= 1e-7
    assert float((rp["upper"] - r0["upper"]).abs().max()) <= 1e-7


def test_t3_gate_348d_exact_examples():
    t = lambda x: torch.tensor([[x]], dtype=torch.float64)
    lo1, hi1, b1 = _bracket_348(t(0.5), t(0.5), t(0.375), t(0.5), t(0.5), t(0.625), torch.tensor([[0.0, 0.0], [0.0, 0.25]], dtype=torch.float64))
    assert abs(hi1 - math.log(13.0 / 6.0)) <= 1e-15 and abs(b1 - 0.375) <= 1e-15
    assert math.log(19.0 / 10.0) - 1e-15 <= lo1 <= math.log(2.0)
    lo2, hi2, b2 = _bracket_348(t(-4.0), t(0.5), t(0.5), t(5.0), t(0.5), t(0.5), torch.tensor([[9.0, 0.0], [0.0, 0.0]], dtype=torch.float64))
    assert abs(hi2 - math.log(13.0 / 2.0)) <= 1e-15 and abs(b2 - 0.5) <= 1e-15 and math.isfinite(lo2) and lo2 <= math.log(2.0)


def test_t4_validation():
    U, w = torch.eye(4, dtype=torch.float64), torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    for r, a, pr in (([[0]], [[0]], 0), ([[0]], [[1]], 0), ([[0]], [[2]], 5)):
        with pytest.raises(ValueError):
            sensor_swap_bounds_batch(U, w, torch.tensor(r), torch.tensor(a), precond_rank=pr)
