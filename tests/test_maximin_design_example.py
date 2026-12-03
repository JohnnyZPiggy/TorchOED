from pathlib import Path
import math
import runpy


def test_maximin_design_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/maximin_design.py"), run_name="example")
    result = example["main"]()
    # Exact maximin values of the #856 example (P3_GATE §163): D R* = 1/sqrt(2); A 1/T* = (9/4)/(3/2 + sqrt(2)).
    for criterion, best in (("D", 2 ** -0.5), ("A", 2.25 / (1.5 + math.sqrt(2)))):
        out = result[criterion]
        assert out["reason"] == "certified" and out["ratio_bound"] >= 0.99
        assert out["ratio_bound"] * best <= out["worst_efficiency_lower"] * (1 + 1e-9)
        assert out["worst_efficiency_lower"] <= best * (1 + 1e-9)
