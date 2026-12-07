import json
import math
from pathlib import Path
import runpy

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MOD = runpy.run_path(str(ROOT / "benchmarks/oedbench/catalogue_grid.py"))


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("model", ["linear", "interaction"])
def test_cube_closed_form(k, model):
    d = MOD["solve"](dict(id="", family="cube-grid3", k=k, model=model, criterion="D"), tol=1e-10)
    a = MOD["solve"](dict(id="", family="cube-grid3", k=k, model=model, criterion="A"), tol=1e-10)
    assert d["value"] == pytest.approx(0.0, abs=1e-8)
    assert a["value"] == pytest.approx(-a["p"], abs=1e-8)


@pytest.mark.parametrize("q", [3, 4])
def test_simplex_closed_form(q):
    lin = MOD["solve"](dict(id="", family="simplex-lattice4", k=q, model="linear", criterion="D"), tol=1e-10)
    assert lin["value"] == pytest.approx(-q * math.log(q), abs=1e-8)
    quad = MOD["solve"](dict(id="", family="simplex-lattice4", k=q, model="quadratic", criterion="D"), tol=1e-10)
    pts = [torch.eye(q, dtype=torch.float64)[i] for i in range(q)]
    pts += [0.5 * (pts[i] + pts[j]) for i in range(q) for j in range(i + 1, q)]
    X2 = torch.stack(pts)
    F2 = torch.stack([X2[:, i] for i in range(q)] + [X2[:, i] * X2[:, j] for i in range(q) for j in range(i + 1, q)], dim=1)
    M2 = F2.mT @ F2 / len(X2)
    assert quad["value"] == pytest.approx(float(torch.linalg.slogdet(M2).logabsdet), abs=1e-8)


def test_committed_catalogue():
    cat = json.loads((ROOT / "reports/i1-catalogue-grid/catalogue.json").read_text(encoding="utf-8"))
    expected_ids = [p["id"] for p in MOD["problems"]()]
    entries = cat["entries"]
    assert len(entries) == 99 and len({r["id"] for r in entries}) == 99
    assert [r["id"] for r in entries] == expected_ids
    for r in entries:
        if r["status"] != "PASS":
            continue
        assert r["efficiency_bound"] >= 1 - 1e-6
        X = torch.tensor([s["point"] for s in r["support"]], dtype=torch.float64)
        w = torch.tensor([s["weight"] for s in r["support"]], dtype=torch.float64)
        w /= w.sum()
        _, F = MOD["features"](r["family"], r["k"], r["model"], points=X)
        M = F.mT @ (w[:, None] * F)
        if r["criterion"] == "D":
            val = float(torch.linalg.slogdet(M).logabsdet)
        else:
            if r["criterion"] == "I":
                _, F_all = MOD["features"](r["family"], r["k"], r["model"])
                B = F_all.mT @ F_all / len(F_all)
            else:
                B = torch.eye(M.shape[0], dtype=torch.float64)
            val = float(-(B @ torch.linalg.inv(M)).trace())
        assert val == pytest.approx(r["value"], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize(("k", "m_expected"), [(2, 13), (3, 33)])
def test_ball_closed_form(k, m_expected):
    d = MOD["solve"](dict(id="", family="ball-grid5", k=k, model="linear", criterion="D"), tol=1e-10)
    a = MOD["solve"](dict(id="", family="ball-grid5", k=k, model="linear", criterion="A"), tol=1e-10)
    assert d["m"] == m_expected and a["m"] == m_expected
    assert d["value"] == pytest.approx(-k * math.log(k), abs=1e-8)
    assert a["value"] == pytest.approx(-(1 + k ** 2), abs=1e-8)


def test_committed_ball_catalogue():
    cat = json.loads((ROOT / "reports/i1-catalogue-ball/catalogue.json").read_text(encoding="utf-8"))
    entries = cat["entries"]
    expected_ids = [p["id"] for p in MOD["ball_problems"]()]
    assert len(entries) == 45 and len({r["id"] for r in entries}) == 45
    assert [r["id"] for r in entries] == expected_ids
    assert all(r["status"] == "PASS" and r["efficiency_bound"] >= 1 - 1e-6 for r in entries)
