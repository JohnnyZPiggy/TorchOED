"""Tests for examples/gradient_pce_decay.py (#1271)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from gradient_pce_decay import main


def test_gradient_pce_decay_matches_grid_oracle():
    out = main()
    assert out["val_grad"] >= out["val_grid"] - 1e-3
    assert abs(out["x_grad"] - out["x_grid"]) <= 0.05
