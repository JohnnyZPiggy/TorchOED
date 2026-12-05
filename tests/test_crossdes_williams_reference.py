import json
from pathlib import Path

import torch

from torchoed import carryover_counts, williams_design

REF = Path(__file__).resolve().parents[1]/"reports/p4-crossdes-williams/williams.json"


def test_williams_design_equals_crossdes_reference():
    data = json.loads(REF.read_text(encoding="utf-8"))
    assert data["crossdes"] == "1.1.2"
    assert [e["t"] for e in data["williams"]] == list(range(2, 10))
    for e in data["williams"]:
        t = e["t"]
        assert e["status"] == "PASS"
        ref = torch.tensor(e["design"], dtype=torch.int64)-1
        assert torch.equal(williams_design(t), ref)
        counts = carryover_counts(ref, t)
        off = ~torch.eye(t, dtype=torch.bool)
        assert torch.all(counts[off] == (1 if t % 2 == 0 else 2))
        assert torch.all(counts.diagonal() == 0)
