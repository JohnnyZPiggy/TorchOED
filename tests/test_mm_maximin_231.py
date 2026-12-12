from pathlib import Path
from runpy import run_path
import math

import torch

bench = run_path(str(Path(__file__).resolve().parents[1] / "reports/p9-mm-maximin-exit/bench.py"))
CASES, DT, grid, features, rescore, box = (bench[k] for k in ("CASES", "DT", "grid", "features", "rescore", "box"))


def test_mm_maximin_231_oracle():
    x = torch.linspace(0, 1, 20_001, dtype=DT)
    for a, b, points, weights, atoms, q, ref in CASES:
        z, w, k, prob = (torch.tensor(v, dtype=DT) for v in (points, weights, atoms, q))
        efficiency, _ = rescore(z, w, grid(a, b, atoms, 20_001))
        assert abs(efficiency - ref) <= 1e-10
        F = features(z, k)
        H = torch.linalg.inv(F.mT @ (w[:, None] * F))
        candidates = features(x, k)
        s = ((candidates @ H) * candidates).sum(-1)
        assert (prob @ s).max() / 2 <= 1 + 1e-9


def test_mm_maximin_231_box_solver():
    u, v = math.sqrt(2), math.sqrt(6)
    point = (2 * u - v) / (v - u)
    x = torch.cat((torch.arange(1, 51, dtype=DT) / 50, torch.tensor([point], dtype=DT))).unique()
    r = box(x, 1, 2, eps=.25, tol=1e-3)
    assert r["reason"] == "certified"
    assert r["lower"] <= r["upper"]
    value, _ = rescore(x, r["weights"], grid(1, 2, [], 20_001))
    assert value >= 8 * point * (1 - point) / (1 + point)**2 - .02
