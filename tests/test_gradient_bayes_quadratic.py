"""Tests for examples/gradient_bayes_quadratic.py (#1270)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from gradient_bayes_quadratic import main


def test_gradient_bayes_quadratic_matches_brute_force_and_exact():
    out = main()
    exact = 0.5 * math.log(26.0)
    assert out["best"]["value"] >= exact - 1e-9
    assert out["grid_max"] <= out["best"]["value"] + 1e-9
    assert math.isclose(out["grid_max"], exact, rel_tol=0.0, abs_tol=1e-12)
