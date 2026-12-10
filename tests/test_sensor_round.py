"""Tests for §205 sensor_round greedy/top-k + 1-swap rounding (#1429)."""

import itertools
import math
import pytest
import torch

from torchoed.solvers.sensor import _greedy_sensor_subset, sensor_placement, sensor_round


def _dense_psi(K: torch.Tensor, subset: list[int], sigma: float) -> float:
    idx = torch.tensor(subset, dtype=torch.int64)
    L = K[idx][:, idx] / (sigma * sigma)
    return float(torch.linalg.slogdet(torch.eye(len(subset), dtype=torch.float64) + L).logabsdet)


def test_section_205_oracle():
    G = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64)
    K = G @ G.T
    w = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0], dtype=torch.float64)
    res = sensor_round(K, 2, sigma=1.0, weights=w, upper=math.log(208.0 / 27.0))
    assert res["subset"].tolist() == [0, 3]
    assert res["greedy_value"] == pytest.approx(math.log(7.0), abs=1e-12)
    assert res["topk_value"] == pytest.approx(math.log(7.0), abs=1e-12)
    assert res["loss"] == pytest.approx(math.log(208.0 / 189.0), abs=1e-12)
    assert res["start"] == "greedy"


def test_enumeration_and_one_swap_optimality():
    gen = torch.Generator().manual_seed(2051429)
    for _ in range(30):
        m = int(torch.randint(4, 9, (), generator=gen))
        r = int(torch.randint(1, 6, (), generator=gen))
        k = int(torch.randint(1, m, (), generator=gen))
        sigma = math.sqrt(0.3 + 2.7 * float(torch.rand((), generator=gen, dtype=torch.float64)))
        U = torch.randn((r, m), generator=gen, dtype=torch.float64)
        K = U.T @ U
        sp = sensor_placement(K, k, sigma=sigma, tol=1e-10)
        upper = float(sp["value"]) + float(sp["gap"])
        res = sensor_round(K, k, sigma=sigma, weights=sp["weights"], upper=upper)
        opt = max(_dense_psi(K, list(c), sigma) for c in itertools.combinations(range(m), k))
        assert res["greedy_value"] >= (1.0 - (1.0 - 1.0 / k) ** k) * opt - 1e-12
        assert res["value"] >= max(res["greedy_value"], res["topk_value"]) - 1e-12
        assert res["loss"] >= opt - res["value"] - 1e-10
        sub = set(res["subset"].tolist())
        for i in sub:
            for j in set(range(m)) - sub:
                assert _dense_psi(K, sorted((sub - {i}) | {j}), sigma) <= res["value"] + 1e-10


def test_greedy_gains_and_validation():
    gen = torch.Generator().manual_seed(2050003)
    for _ in range(10):
        m = int(torch.randint(5, 10, (), generator=gen))
        k = int(torch.randint(2, m, (), generator=gen))
        U = torch.randn((4, m), generator=gen, dtype=torch.float64)
        L = U.T @ U
        sel, gains = _greedy_sensor_subset(L, k)
        prev = 0.0
        for step in range(k):
            cur = _dense_psi(L, sel[: step + 1], 1.0)
            assert gains[step] == pytest.approx(cur - prev, abs=1e-10)
            prev = cur
    with pytest.raises(ValueError):
        sensor_round(torch.eye(4, dtype=torch.float64), 0)
