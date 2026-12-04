from pathlib import Path
import runpy

from torchoed import box_certificate


def test_continuous_design_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/continuous_design.py"), run_name="example")
    results = example["main"]()
    # P4_GATE §166/§168: k = 2 D optimum log(u^2 v (u - v)(u + v - 2u^2)) = -4.47177641934328.
    assert abs(results["D"]["value"] - (-4.47177641934328)) <= 1e-6
    for criterion, result in results.items():
        assert result["reason"] == "target"
        assert result["efficiency_bound"] >= 1 - 1e-6
        assert abs(float(result["weights"].sum()) - 1) <= 1e-12
        fresh = box_certificate(result["X"], result["weights"], criterion, depth=result["depth"])
        assert abs(fresh["efficiency_bound"] - result["efficiency_bound"]) <= 1e-12 * result["efficiency_bound"]
