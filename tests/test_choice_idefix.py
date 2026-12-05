import json
from pathlib import Path

import torch

from torchoed import choice_error


def test_idefix_cea_db_error():
    path = Path(__file__).resolve().parents[1] / "reports/p4-idefix-cea/run3/cea.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    X = torch.tensor(data["design"], dtype=torch.float64).reshape(8, 2, 7)
    draws = torch.tensor(data["draws"], dtype=torch.float64)
    # idefix 1.1.0 CEA DB.error, r-oracle run 47438968493 (PR #1034); Architect pure-Python re-score 2.0120350086387213.
    assert data["idefix"] == "1.1.0" and data["status"] == "PASS"
    assert abs(choice_error(X, draws, "D") - data["db_error"]) <= 1e-12 * data["db_error"]
