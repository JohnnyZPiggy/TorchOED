from pathlib import Path
import runpy


def test_alpha_design_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/alpha_design.py"), run_name="example")
    out = example["main"]()
    result, dense = out["result"], out["dense"]
    # P4_GATE §170 case (c): the maximum over all 125 normalized arrays is 285/421 (enumerated in tests/test_alpha_design.py).
    assert abs(result["A_efficiency"] - 285 / 421) <= 1e-12
    assert abs(dense["A_efficiency"] - result["A_efficiency"]) <= 1e-10
    assert result["blocks"].shape == (10, 4)
    for replicate in (result["blocks"][:5], result["blocks"][5:]):
        assert sorted(replicate.reshape(-1).tolist()) == list(range(20))
