"""Tests for committed I1 simplex-lattice grid-free certificate results (#1223)."""
import json
from pathlib import Path

import pytest
import torch

from torchoed import polynomial_features, scheffe_features, simplex_certificate, simplex_lattice

ROOT = Path(__file__).resolve().parents[1]
CAT_PATH = ROOT / "reports/i1-catalogue-grid/catalogue.json"
RES_PATH = ROOT / "reports/i1-catalogue-simplex-cert/results.json"


def test_simplex_certificate_results():
    cat = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    entries = {e["id"]: e for e in cat["entries"] if e.get("family") == "simplex-lattice4" and e.get("model") == "quadratic"}
    res = json.loads(RES_PATH.read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in res["entries"]}
    assert set(rows) == set(entries) and len(rows) == 18
    for rid, r in rows.items():
        q, crit = r["q"], r["criterion"]
        if q == 8 or crit == "A":
            assert r["status"] == "NOT_RUN" and r.get("reason")
            continue
        assert r["status"] in ("PASS", "NOT_RUN")
        if r["status"] != "PASS":
            continue
        assert 0.0 < r["efficiency_bound"] <= 1.0 + 1e-12
        cval = float(entries[rid]["value"])
        if crit == "I":
            assert r["value"] == pytest.approx(cval, rel=1e-9, abs=0)
        elif crit == "D":
            Lq = simplex_lattice(q, 4)
            G = torch.linalg.lstsq(scheffe_features(Lq, "quadratic"), polynomial_features(Lq[:, :q - 1], 2)).solution
            expected_diff = 2.0 * torch.linalg.slogdet(G).logabsdet.item()
            assert r["value"] == pytest.approx(cval + expected_diff, rel=1e-9, abs=1e-12)
    q3d = entries["simplex4-q3-scheffe-quadratic-D"]
    r_q3d = rows["simplex4-q3-scheffe-quadratic-D"]
    assert r_q3d["status"] == "PASS" and r_q3d["efficiency_bound"] >= 0.999
    X = torch.tensor([s["point"][:2] for s in q3d["support"]], dtype=torch.float64)
    w = torch.tensor([s["weight"] for s in q3d["support"]], dtype=torch.float64)
    recomp = simplex_certificate(X, w, "D", depth=r_q3d["depth"])
    assert recomp["upper"] == pytest.approx(r_q3d["upper"], rel=1e-12, abs=0)
