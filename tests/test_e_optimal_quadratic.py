"""Test for examples/e_optimal_quadratic.py against the §177 V = 1/5 oracle."""
import importlib.util
from pathlib import Path


def test_e_optimal_quadratic_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "e_optimal_quadratic.py"
    spec = importlib.util.spec_from_file_location("e_optimal_quadratic", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.main()
    assert out["efficiency_bound"] >= 1.0 - 1e-3
    assert out["value"] <= 0.2 + 1e-12
    assert out["upper"] >= 0.2 - 1e-12
