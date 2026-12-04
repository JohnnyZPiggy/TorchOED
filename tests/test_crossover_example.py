from pathlib import Path
import runpy


def test_crossover_williams_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/crossover_williams.py"), run_name="example")
    design, counts = example["main"]()
    # Hand-built Williams square for t = 4 (base sequence 0, 1, 3, 2): each ordered pair a != c occurs once.
    assert design.tolist() == [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]
    assert counts.tolist() == [[0 if a == c else 1 for c in range(4)] for a in range(4)]
