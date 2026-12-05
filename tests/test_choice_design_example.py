from pathlib import Path
import runpy


def test_choice_design_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/choice_design.py"), run_name="example")
    results = example["main"]()
    # Enumeration over all 144 designs (tests/test_choice_design.py, same call): local D minimum 0.771540317407622.
    assert abs(results["local D"]["error"] - 0.771540317407622) <= 1e-12 * 0.771540317407622
    assert all(result["converged"] for result in results.values())
