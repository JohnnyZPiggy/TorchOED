from pathlib import Path
import runpy


def test_exact_d_optimal_2cubed_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/exact_d_optimal_2cubed.py"), run_name="example")
    result = example["main"]()
    # Exhaustive enumeration of all subsets of the 8 corners: max det(X'X) = 256 * 2**(n - 4).
    assert {n: r["det"] for n, r in result.items()} == {4: 256, 5: 512, 6: 1024, 7: 2048}
