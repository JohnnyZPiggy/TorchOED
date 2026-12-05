import json
from pathlib import Path
import runpy

import pytest
import torch
from torchoed import approximate_design, polynomial_features

ROOT = Path(__file__).resolve().parents[1]
helpers = runpy.run_path(str(ROOT/"benchmarks/oedbench/catalogue.py"))
CAT = json.loads((ROOT/"reports/i1-catalogue/catalogue.json").read_text(encoding="utf-8"))["entries"]


def test_dense_values():
    for row in CAT:
        if row["status"] != "PASS":
            continue
        X = torch.tensor([p["point"] for p in row["support"]], dtype=torch.float64)
        w = torch.tensor([p["weight"] for p in row["support"]], dtype=X.dtype); w /= w.sum()
        F = polynomial_features(X, 2); M = F.mT@(w[:, None]*F)
        B = helpers["moments"](row["k"]) if row["criterion"] == "I" else torch.eye(len(M), dtype=M.dtype)
        value = torch.linalg.slogdet(M).logabsdet if row["criterion"] == "D" else -(B@torch.linalg.inv(M)).trace()
        assert float(value) == pytest.approx(row["value"], abs=1e-4)


def test_k6_grid_oracle():
    grid = torch.cartesian_prod(*[torch.tensor([-1., 0., 1.], dtype=torch.float64)]*6)
    F = polynomial_features(grid, 2)
    for row in CAT:
        if row["k"] != 6 or row["status"] != "PASS":
            continue
        B = helpers["moments"](6) if row["criterion"] == "I" else None
        oracle = approximate_design(F, row["criterion"], B=B)
        assert float(oracle["efficiency_bound"]) >= 1-1e-6
        assert row["value"] >= float(oracle["value"])-1e-6
        assert row["efficiency_bound"] <= 1+1e-9


def test_reuse_integrity():
    source = json.loads((ROOT/helpers["SOURCE"]).read_text(encoding="utf-8"))
    actual = {r["id"]: r for r in CAT}
    assert len(CAT) == 18
    for row in source["results"]:
        for key in ("support", "value", "efficiency_bound", "upper", "depth", "iterations", "reason"):
            assert actual[row["id"]][key] == row[key]
        assert actual[row["id"]]["source_git_sha"] == source["git_sha"]
