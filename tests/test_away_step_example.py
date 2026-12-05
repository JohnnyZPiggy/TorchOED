import math
from pathlib import Path
import runpy

import torch


def test_away_step_design_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/away_step_design.py"), run_name="example")
    result = example["main"]()
    assert set(result) == {"D", "A"}
    expected_keys = {"support", "weights", "value", "bound", "iterations", "pairwise_iterations", "pairwise_support"}
    for crit in ("D", "A"):
        assert set(result[crit]) == expected_keys
        assert result[crit]["support"] == [0, 50, 100]
        assert result[crit]["bound"] >= 1 - 1e-10

    for got, ref in zip(result["D"]["weights"], (1 / 3, 1 / 3, 1 / 3)):
        assert abs(got - ref) <= 1e-6
    for got, ref in zip(result["A"]["weights"], (1 / 4, 1 / 2, 1 / 4)):
        assert abs(got - ref) <= 1e-6
    assert abs(result["D"]["value"] - math.log(4 / 27)) <= 1e-9
    assert abs(result["A"]["value"] - (-8.0)) <= 1e-8

    x = torch.linspace(-1, 1, 101, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), 1)
    w_d = torch.zeros(101, dtype=torch.float64)
    w_d[[0, 50, 100]] = torch.tensor([1 / 3, 1 / 3, 1 / 3], dtype=torch.float64)
    M_d_inv = torch.linalg.inv((F.T * w_d) @ F)
    assert ((F @ M_d_inv) * F).sum(1).max().item() <= 3.0 + 1e-12

    w_a = torch.zeros(101, dtype=torch.float64)
    w_a[[0, 50, 100]] = torch.tensor([1 / 4, 1 / 2, 1 / 4], dtype=torch.float64)
    M_a_inv = torch.linalg.inv((F.T * w_a) @ F)
    tr_a = torch.trace(M_a_inv).item()
    assert abs(tr_a - 8.0) <= 1e-12
    assert ((F @ (M_a_inv @ M_a_inv)) * F).sum(1).max().item() <= tr_a + 1e-12
