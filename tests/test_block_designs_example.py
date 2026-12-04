from pathlib import Path
import runpy

import torch


def test_block_designs_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/block_designs.py"), run_name="example")
    diag, fit = example["main"]()
    # BIBD efficiency factor v(k - 1)/(k(v - 1)) = 7/9; noise-free responses recover tau exactly.
    for key in ("A_efficiency", "D_efficiency", "E_efficiency"):
        assert abs(diag[key] - 7 / 9) <= 1e-12
    assert torch.allclose(fit["effects"], torch.arange(7, dtype=torch.float64) - 3.0, atol=1e-12)
