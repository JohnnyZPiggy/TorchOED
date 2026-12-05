import json
import math
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


def test_page_matches_catalogue(monkeypatch, tmp_path):
    page = runpy.run_path(str(ROOT/"benchmarks/oedbench/page.py"))
    committed = (ROOT/"website/oedbench.md").read_text(encoding="utf-8")
    monkeypatch.setitem(page["main"].__globals__, "ROOT", tmp_path)
    (tmp_path/"reports/i1-catalogue").mkdir(parents=True)
    (tmp_path/"reports/i1-catalogue-grid").mkdir(parents=True)
    (tmp_path/"website").mkdir()
    (tmp_path/page["SOURCE"]).write_bytes((ROOT/page["SOURCE"]).read_bytes())
    (tmp_path/page["GRID"]).write_bytes((ROOT/page["GRID"]).read_bytes())
    assert page["main"]() == committed
    entries = json.loads((ROOT/page["SOURCE"]).read_text(encoding="utf-8"))["entries"]
    rows = [line for line in committed.splitlines() if line.startswith("| cube-")]
    assert len(rows) == len(entries) == 18
    for row, e in zip(rows, entries):
        assert row.startswith(f"| {e['id']} | {e['k']} | {e['criterion']} | ")
        bound = float(row.split(" | ")[4])
        assert bound <= e["efficiency_bound"] and math.isclose(bound, e["efficiency_bound"], abs_tol=1e-9)


def test_page_grid_v1_rows():
    page = runpy.run_path(str(ROOT/"benchmarks/oedbench/page.py"))
    committed = (ROOT/"website/oedbench.md").read_text(encoding="utf-8")
    entries = json.loads((ROOT/page["GRID"]).read_text(encoding="utf-8"))["entries"]
    rows = [line for line in committed.splitlines() if line.startswith(("| grid3-", "| simplex4-"))]
    assert len(rows) == len(entries) == 99
    for row, e in zip(rows, entries):
        cols = [c.strip() for c in row.strip("|").split("|")]
        assert cols[0] == e["id"] and int(cols[1]) == e["m"] and int(cols[2]) == e["p"]
        bound = float(cols[5])
        assert bound <= e["efficiency_bound"] and math.isclose(bound, e["efficiency_bound"], abs_tol=1e-9)
