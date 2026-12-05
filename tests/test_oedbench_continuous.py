import json
import math
from pathlib import Path
import runpy

import pytest
import torch
from torchoed import box_certificate

ROOT = Path(__file__).resolve().parents[1]
runner = runpy.run_path(str(ROOT / "benchmarks/oedbench/continuous.py"))
PROBLEMS = json.loads((ROOT / "benchmarks/oedbench/problems.json").read_text(encoding="utf-8"))["problems"]
REPORT = json.loads((ROOT / "reports/i1-oedbench-continuous/results.json").read_text(encoding="utf-8"))


def test_closed_form_oracles():
    by_id = {p["id"]: p for p in PROBLEMS}
    d_row = runner["solve"](by_id["cube-k1-quad-D"])
    assert d_row["value"] == pytest.approx(math.log(4 / 27), abs=1e-6)
    assert d_row["reason"] == "target"
    a_row = runner["solve"](by_id["cube-k1-quad-A"])
    assert a_row["value"] == pytest.approx(-8.0, rel=1e-5)


def test_fresh_certificate_on_committed_report():
    by_id = {p["id"]: p for p in PROBLEMS}
    moments = runner["moments"]
    for row in REPORT["results"]:
        p = by_id[row["id"]]
        if row["status"] != "PASS" or p["k"] > 2:
            continue
        k, criterion = p["k"], p["criterion"]
        X = torch.tensor([s["point"] for s in row["support"]], dtype=torch.float64)
        w = torch.tensor([s["weight"] for s in row["support"]], dtype=torch.float64)
        w = w / w.sum()
        B = moments(k) if criterion == "I" else None
        cert = box_certificate(X, w, criterion, B=B, depth=row["depth"], max_elements=40**k)
        assert cert["efficiency_bound"] == pytest.approx(row["efficiency_bound"], abs=1e-4)


def test_report_shape_and_gains():
    rows = REPORT["results"]
    assert [r["id"] for r in rows] == [p["id"] for p in PROBLEMS]
    for p, row in zip(PROBLEMS, rows):
        if p["k"] == 5:
            assert row["status"] == "NOT_RUN"
        elif row["status"] == "PASS":
            assert row["gain"] == pytest.approx(row["value"] - row["grid_value"], abs=1e-15)
