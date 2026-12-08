"""Tests for examples/variational_eig_bounds.py against the §179 linear-Gaussian oracle."""
import math
from pathlib import Path
import runpy


def test_variational_eig_bounds_example():
    mod = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/variational_eig_bounds.py"),
        run_name="example",
    )
    rows = mod["main"](n=50_000)
    assert len(rows) == 6
    assert abs(float(rows[0]["exact"]) - math.log(3.0)) <= 1e-12
    bound_rows = [r for r in rows if r["target"] is not None]
    assert len(bound_rows) == 4
    for r in bound_rows:
        est, se, target = float(r["estimate"]), float(r["se"]), float(r["target"])
        assert abs(est - target) <= 4.0 * se
        if r["estimator"] == "posterior_eig_bound":
            assert est <= math.log(3.0) + 4.0 * se
        else:
            assert est >= math.log(3.0) - 4.0 * se
