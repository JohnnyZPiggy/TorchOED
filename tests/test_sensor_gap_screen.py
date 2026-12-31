import pytest
import torch
from torchoed import sensor_gap_bound, sensor_placement


def test_t1_gate_341d_exact_example():
    U = torch.tensor([[3.0, 2.0, 1.0]], dtype=torch.float64)
    w = torch.tensor([0.9, 0.1, 0.0], dtype=torch.float64)
    res = sensor_gap_bound(U, w, 1, sigma=1.0, cg_tol=1e-14, screen=True)
    assert abs(res["gap"] - 1.0 / 19.0) <= 1e-12
    assert res["fixed_zero"].tolist() == [False, True, True]
    assert res["fixed_one"].tolist() == [True, False, False]


def test_t2_safety_oracle_and_t3_default():
    g = torch.Generator().manual_seed(2593)
    U = torch.randn((20, 60), generator=g, dtype=torch.float64)
    K = U.T @ U
    w_star = sensor_placement(K, 5, sigma=1.0, tol=1e-10)["weights"]
    for tol in (1e-2, 1e-4):
        w_t = sensor_placement(K, 5, sigma=1.0, tol=tol)["weights"]
        res = sensor_gap_bound(U, w_t, 5, sigma=1.0, screen=True)
        fz, fo = res["fixed_zero"], res["fixed_one"]
        if bool(fz.any()):
            assert bool((w_star[fz] <= 1e-6).all())
        if bool(fo.any()):
            assert bool((w_star[fo] >= 1.0 - 1e-6).all())
        base = sensor_gap_bound(U, w_t, 5, sigma=1.0, screen=False)
        assert set(base.keys()) == {"gap", "grad_lower", "grad_upper", "cg_iterations"}
        assert base["gap"] == res["gap"] and base["cg_iterations"] == res["cg_iterations"]
        assert torch.equal(base["grad_lower"], res["grad_lower"])
        assert torch.equal(base["grad_upper"], res["grad_upper"])


def test_t4_gate_351b_witness_and_t5_k_eq_m():
    U4 = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    r4 = sensor_gap_bound(U4, torch.ones(2, dtype=torch.float64), 1, sigma=1.0, screen=True)
    assert not bool(r4["fixed_zero"].any()) and not bool(r4["fixed_one"].any())

    U5 = torch.randn((3, 4), generator=torch.Generator().manual_seed(2593), dtype=torch.float64)
    r5 = sensor_gap_bound(U5, torch.ones(4, dtype=torch.float64), 4, sigma=1.0, screen=True)
    assert bool(r5["fixed_one"].all()) and not bool(r5["fixed_zero"].any())

    with pytest.raises(ValueError):
        sensor_gap_bound(U5, torch.ones(4, dtype=torch.float64), 2, screen=1)
