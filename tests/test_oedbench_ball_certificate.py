"""Tests for committed I1 ball-catalogue grid-free certificate results (#1210)."""
import json
from pathlib import Path

import pytest
import torch

from torchoed import ball_certificate

ROOT = Path(__file__).resolve().parents[1]
CAT_PATH = ROOT / "reports/i1-catalogue-ball/catalogue.json"
RES_PATH = ROOT / "reports/i1-catalogue-ball-cert/results.json"


def test_ball_certificate_results():
    cat = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    quads = {e["id"]: e for e in cat["entries"] if e["model"] == "quadratic"}
    res = json.loads(RES_PATH.read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in res["entries"]}
    assert set(rows) == set(quads) and len(rows) == 15
    for rid, r in rows.items():
        if r["status"] == "PASS":
            cval = float(quads[rid]["value"])
            assert r["value"] == pytest.approx(cval, rel=1e-9, abs=0)
            assert 0.0 < r["efficiency_bound"] <= 1.0 + 1e-12
    k2d = quads["ball5-k2-quadratic-D"]
    X = torch.tensor([s["point"] for s in k2d["support"]], dtype=torch.float64)
    w = torch.tensor([s["weight"] for s in k2d["support"]], dtype=torch.float64)
    r_k2d = rows["ball5-k2-quadratic-D"]
    recomp = ball_certificate(X, w, "D", depth=r_k2d["depth"])
    assert recomp["upper"] == pytest.approx(r_k2d["upper"], rel=1e-12, abs=0)
