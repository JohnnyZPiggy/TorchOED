import math
from pathlib import Path
import json
import runpy

import pytest
import torch

runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/oedbench/run.py"))


def test_uniform_moment_oracles():
    expected = torch.tensor([[1, 0, 1/3], [0, 1/3, 0], [1/3, 0, 1/5]], dtype=torch.float64)
    torch.testing.assert_close(runner["moments"](1), expected, rtol=1e-15, atol=0)
    points = -1+(torch.arange(2000, dtype=torch.float64)+.5)/1000
    grid = torch.cartesian_prod(points, points)
    from torchoed import polynomial_features
    F = polynomial_features(grid, 2, max_elements=24_000_000)
    torch.testing.assert_close(runner["moments"](2), F.mT@F/len(F), rtol=0, atol=1e-6)


@pytest.fixture(scope="module")
def small_results():
    problems = json.loads((Path(__file__).resolve().parents[1] /
                           "benchmarks/oedbench/problems.json").read_text(encoding="utf-8"))["problems"]
    return {p["id"]: runner["solve"](p) for p in problems if p["k"] <= 2}


def test_exact_design_oracles(small_results):
    D = small_results["cube-k1-quad-D"]
    A = small_results["cube-k1-quad-A"]
    for row, weights in ((D, [1/3]*3), (A, [.25, .5, .25])):
        assert [x["point"] for x in row["support"]] == [[-1.], [0.], [1.]]
        assert [x["weight"] for x in row["support"]] == pytest.approx(weights, abs=1e-6)
    assert D["value"] == pytest.approx(math.log(4/27), abs=1e-8)
    assert D["box_efficiency_bound"] >= 1-1e-6
    u, v = (105+5*math.sqrt(57))/192, (405+65*math.sqrt(57))/1536
    square = small_results["cube-k2-quad-D"]
    assert square["value"] == pytest.approx(math.log(u*u*v*(u-v)*(u+v-2*u*u)), abs=1e-8)
    assert square["box_efficiency_bound"] >= 1-1e-6
    assert A["value"] == pytest.approx(-8., rel=1e-8)  # Architect ruling7421647093: public maximization sign.


def test_box_contains_grid(small_results):
    for row in small_results.values():
        assert row["box_efficiency_bound"] <= row["grid_efficiency_bound"]*(1+1e-9)


@pytest.mark.parametrize("field,value", [("k", 0), ("degree", 1), ("criterion", "E"), ("levels", 2)])
def test_problem_boundary(field, value):
    problem = dict(id="invalid", k=1, degree=2, criterion="D", levels=5)
    problem[field] = value
    with pytest.raises(ValueError):
        runner["solve"](problem)
