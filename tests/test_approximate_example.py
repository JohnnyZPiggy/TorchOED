from pathlib import Path
import runpy


def test_approximate_rounding_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/approximate_rounding.py"), run_name="example")
    result = example["main"]()
    # §149.5: weights 1/3 on x = -1, 0, 1 (ids 0, 50, 100); §151 with n = 9: 3 runs each, epsilon = 1.
    assert result["support"] == [0, 50, 100]
    assert result["ids"] == [0]*3 + [50]*3 + [100]*3
    assert result["bound"] >= 1 - 1e-12
    assert abs(result["epsilon"] - 1) <= 1e-9
