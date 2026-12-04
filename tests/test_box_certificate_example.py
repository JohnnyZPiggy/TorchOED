from pathlib import Path
import runpy


def test_box_certificate_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/box_certificate.py"), run_name="example")
    uniform, optimal = example["main"]()
    # Exact (Fraction): equal weights on the 3x3 grid give max d = 29/4 at the corners; Kiefer's design gives p = 6.
    assert abs(uniform["upper"] - 29 / 4) <= 1e-12 * 29 / 4
    assert abs(uniform["efficiency_bound"] - 24 / 29) <= 1e-12
    assert abs(optimal["upper"] - 6) <= 1e-11
    assert abs(optimal["efficiency_bound"] - 1) <= 1e-11
