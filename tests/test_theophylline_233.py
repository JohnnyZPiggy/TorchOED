from pathlib import Path
from runpy import run_path
import math

import torch
from torchoed import sampling_time_design

module = run_path(str(Path(__file__).resolve().parents[1] / "reports/p8-theophylline/bench.py"))
DT, NODES, LOGDET, rescore, sensitivity, bounds = (
    module[k] for k in ("DT", "NODES", "LOGDET", "rescore", "sensitivity", "bounds")
)


def test_theophylline_reference():
    w = torch.full((3,), 1/3, dtype=DT)
    value, d = rescore(NODES, w, torch.linspace(0, 30, 20_001, dtype=DT))
    assert abs(value - LOGDET) <= 1e-10
    assert d.max() <= 3 + 1e-9
    _, nodes_d = rescore(NODES, w, NODES)
    assert (nodes_d - 3).abs().max() <= 1e-9


def test_theophylline_solver():
    r = sampling_time_design(sensitivity, 24, n_grid=1001, derivative_bounds=bounds(24))
    value, _ = rescore(r["times"], r["weights"], NODES)
    efficiency = math.exp((value-LOGDET)/3)
    assert efficiency >= .999
    assert r["continuum_efficiency_bound"] <= efficiency + 1e-9
