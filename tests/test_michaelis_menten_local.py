"""Tests for Michaelis-Menten local D-optimal design example (P9 gate §175)."""
import math, runpy
from pathlib import Path
import torch
from torchoed import d_optimality, jacobian_features, weighted_information

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/michaelis_menten_local.py"


def test_michaelis_menten_local():
    mod = runpy.run_path(str(EXAMPLE), run_name="mm_example")
    MM = mod["MichaelisMenten"]
    X = torch.arange(3001, dtype=torch.float64)[:, None] / 3000.0
    x = X[:, 0]
    F_jac = jacobian_features(MM(2.0, 0.5).eval(), X)
    assert torch.allclose(F_jac, torch.stack((x / (0.5 + x), -2.0 * x / (0.5 + x) ** 2), dim=1), atol=1e-14, rtol=0)
    for row in mod["main"]():
        a, b = row["a"], row["b"]
        assert abs(row["value"] - math.log(a**2 / (64 * b**2 * (b + 1) ** 6))) <= 1e-8
        pts, wts = torch.tensor(row["support"]), torch.tensor(row["weights"])
        assert abs(float(wts[(pts - b / (1 + 2 * b)).abs() <= 2 / 3000].sum()) - 0.5) <= 1e-4
        assert abs(float(wts[(pts - 1.0).abs() <= 2 / 3000].sum()) - 0.5) <= 1e-4
    w = torch.rand(3001, generator=torch.Generator().manual_seed(0), dtype=torch.float64) + 1e-3
    w /= w.sum()
    v2 = d_optimality(weighted_information(F_jac, w))
    v1 = d_optimality(weighted_information(jacobian_features(MM(1.0, 0.5).eval(), X), w))
    assert abs(float(v2 - v1) - 2 * math.log(2.0)) <= 1e-10
    runpy.run_path(str(EXAMPLE), run_name="__main__")
