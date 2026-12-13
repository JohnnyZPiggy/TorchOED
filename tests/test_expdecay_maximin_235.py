from pathlib import Path
from runpy import run_path

import torch

b = run_path(str(Path(__file__).resolve().parents[1] / "reports/p9-expdecay-maximin-exit/bench.py"))
DT, CASES, grid, features, rescore = (b[k] for k in ("DT", "CASES", "grid", "features", "rescore"))


def test_expdecay_independent_reference():
    points = torch.linspace(0, 1, 20_001, dtype=DT)
    for lo, hi, x, w, atoms, q, reference, trap, trap_value in CASES:
        x, w, beta, q = (torch.tensor(a, dtype=DT) for a in (x, w, atoms, q))
        ks = grid(lo, hi, atoms, 20_001)
        assert abs(rescore(x, w, ks)[0] - reference) <= 1e-10
        assert abs(rescore(x.new_tensor([0, trap]), x.new_tensor([.5, .5]), ks)[0] - trap_value) <= 1e-12
        F = features(x, beta)
        H = torch.linalg.inv(F.mT @ (w[:, None] * F))
        P = features(points, beta)
        assert (q @ ((P @ H) * P).sum(-1)).max()/2 <= 1 + 1e-9
        assert ((q @ ((F @ H) * F).sum(-1))/2 - 1).abs().max() <= 1e-9


def test_expdecay_finite_solver():
    from torchoed import maximin_design

    lo, hi, xref, _, atoms, _, reference, _, _ = CASES[0]
    x = torch.cat((torch.arange(51, dtype=DT)/50, torch.tensor(xref, dtype=DT))).unique()
    result = maximin_design(features(x, grid(lo, hi, atoms, 60)), "D", tol=1e-6, max_iter=1000)
    value, _ = rescore(x, result["weights"], grid(lo, hi, atoms, 20_001))
    assert reference - .01 <= value <= reference + 1e-9
    assert result["weights"][0] > .3
