import json
from pathlib import Path

import pytest
import torch

from torchoed.blocks import block_design_diagnostics

REF = Path(__file__).resolve().parents[1] / "reports/p4-agricolae-ref"


@pytest.mark.parametrize("v", [7, 9])
def test_agricolae_design_bib_is_a_bibd(v):
    ref = json.loads((REF / f"bib_{v}_3.json").read_text(encoding="utf-8"))
    book, stats = ref["book"], ref["statistics"][0]
    blocks = sorted({int(row["block"]) for row in book})
    design = torch.tensor([[int(row["seq_len(v)"]) - 1 for row in book if int(row["block"]) == j] for j in blocks],
                          dtype=torch.int64)
    diag = block_design_diagnostics(design, v)
    assert design.shape == (stats["blocks"], stats["blockSize"])
    assert diag["is_bibd"] is True
    assert diag["A_efficiency"] == pytest.approx(stats["Efficiency"], abs=1e-12)
