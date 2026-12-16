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
    (tmp_path/"reports/i1-catalogue-ball").mkdir(parents=True)
    (tmp_path/"reports/i1-catalogue-ball-cert").mkdir(parents=True)
    (tmp_path/"reports/i1-catalogue-simplex-cert").mkdir(parents=True)
    (tmp_path/"reports/i1-catalogue-robust").mkdir(parents=True)
    (tmp_path/"website").mkdir()
    (tmp_path/page["SOURCE"]).write_bytes((ROOT/page["SOURCE"]).read_bytes())
    (tmp_path/page["GRID"]).write_bytes((ROOT/page["GRID"]).read_bytes())
    (tmp_path/page["BALL"]).write_bytes((ROOT/page["BALL"]).read_bytes())
    (tmp_path/page["BALL_CERT"]).write_bytes((ROOT/page["BALL_CERT"]).read_bytes())
    (tmp_path/page["SIMPLEX_CERT"]).write_bytes((ROOT/page["SIMPLEX_CERT"]).read_bytes())
    (tmp_path/page["ROBUST"]).write_bytes((ROOT/page["ROBUST"]).read_bytes())
    for _, _, rel, _ in page["R_RUNNERS"] + page["R_RUNNERS_BALL"]:
        (tmp_path/rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path/rel).write_bytes((ROOT/rel).read_bytes())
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


def test_page_ball_v2_rows():
    page = runpy.run_path(str(ROOT/"benchmarks/oedbench/page.py"))
    committed = (ROOT/"website/oedbench.md").read_text(encoding="utf-8")
    entries = json.loads((ROOT/page["BALL"]).read_text(encoding="utf-8"))["entries"]
    rows = [line for line in committed.splitlines() if line.startswith("| ball5-")]
    assert len(rows) == len(entries) == 45
    for row, e in zip(rows, entries):
        cols = [c.strip() for c in row.strip("|").split("|")]
        assert cols[0] == e["id"] and int(cols[1]) == e["m"] and int(cols[2]) == e["p"]
        bound = float(cols[5])
        assert bound <= e["efficiency_bound"] and math.isclose(bound, e["efficiency_bound"], abs_tol=1e-9)


def test_page_r_runner_rows():
    page = runpy.run_path(str(ROOT/"benchmarks/oedbench/page.py"))
    committed = (ROOT/"website/oedbench.md").read_text(encoding="utf-8")
    for label, _, rel, _ in page["R_RUNNERS"]:
        counts = json.loads((ROOT/rel).read_text(encoding="utf-8"))["counts"]
        matches = [line for line in committed.splitlines() if line.startswith(f"| {label} | ")]
        assert len(matches) == 1
        cols = [c.strip() for c in matches[0].strip("|").split("|")]
        got = [int(cols[5]), int(cols[6]), int(cols[7]), int(cols[8])]
        expected = [counts.get(k, 0) for k in ("MATCH", "NO MATCH", "CERT_VIOLATED", "R_ERROR")]
        assert got == expected and sum(got) == 99


def test_page_r_runner_rows_ball():
    page = runpy.run_path(str(ROOT/"benchmarks/oedbench/page.py"))
    committed = (ROOT/"website/oedbench.md").read_text(encoding="utf-8")
    for label, _, rel, _ in page["R_RUNNERS_BALL"]:
        counts = json.loads((ROOT/rel).read_text(encoding="utf-8"))["counts"]
        matches = [line for line in committed.splitlines() if line.startswith(f"| {label} | ")]
        assert len(matches) == 1
        cols = [c.strip() for c in matches[0].strip("|").split("|")]
        got = [int(cols[5]), int(cols[6]), int(cols[7]), int(cols[8])]
        expected = [counts.get(k, 0) for k in ("MATCH", "NO MATCH", "CERT_VIOLATED", "R_ERROR")]
        assert got == expected and sum(got) == 45


def test_page_ball_certificate_rows():
    page = runpy.run_path(str(ROOT/"benchmarks/oedbench/page.py"))
    committed = (ROOT/"website/oedbench.md").read_text(encoding="utf-8")
    sec = committed.split("## Grid-free certificates on the continuous unit ball (catalogue v2, quadratic)", 1)[1]
    entries = json.loads((ROOT/page["BALL_CERT"]).read_text(encoding="utf-8"))["entries"]
    rows = [line for line in sec.splitlines() if line.startswith("| `ball5-")]
    assert len(rows) == len(entries) == 15
    for row, e in zip(rows, entries):
        cols = [c.strip() for c in row.strip("|").split("|")]
        assert cols[0] == f"`{e['id']}`"
        expected = f"{math.floor(e['efficiency_bound']*1e9)/1e9:.9f}" if e["status"] == "PASS" else "NOT_RUN"
        assert cols[5] == expected


def test_page_simplex_certificate_rows():
    page = runpy.run_path(str(ROOT/"benchmarks/oedbench/page.py"))
    committed = (ROOT/"website/oedbench.md").read_text(encoding="utf-8")
    sec = committed.split("## Grid-free certificates on the continuous simplex (catalogue v1, Scheffé quadratic)", 1)[1]
    entries = json.loads((ROOT/page["SIMPLEX_CERT"]).read_text(encoding="utf-8"))["entries"]
    rows = [line for line in sec.splitlines() if line.startswith("| `simplex4-")]
    assert len(rows) == len(entries) == 18
    passed = 0
    for row, e in zip(rows, entries):
        cols = [c.strip() for c in row.strip("|").split("|")]
        assert cols[0] == f"`{e['id']}`"
        expected = f"{math.floor(e['efficiency_bound']*1e9)/1e9:.9f}" if e["status"] == "PASS" else "NOT_RUN"
        assert cols[6] == expected
        passed += cols[6] != "NOT_RUN"
    assert passed == 10
