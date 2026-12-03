from pathlib import Path
import runpy


def test_maximin_certificate_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/maximin_certificate.py"), run_name="example")
    result = example["main"]()
    # Exact §161/§162 values with exact local normalizers (D det 1, A cost 9/4 per scenario; lam = (1/2, 1/2)).
    exact = {("w", "D"): (0.5, 0.5), ("w", "A"): (9 / 16, 0.5), ("v", "D"): (2 ** -0.5, 1.0), ("v", "A"): (0.75, 0.75)}
    for key, values in exact.items():
        for got, want in zip(result[key], values):
            assert got <= want + 1e-12
            assert abs(got - want) <= 1e-7 * want
