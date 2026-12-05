from itertools import combinations
from pathlib import Path
import runpy

import torch


def test_information_batch_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/information_batch.py"), run_name="example")
    out = example["main"]()
    K, noise, ids, gain = out["K"], out["noise_variance"], out["result"]["ids"], out["result"]["gain"]
    batches = torch.tensor(list(combinations(range(len(K)), 4)))
    gains = 0.5 * torch.linalg.slogdet(torch.eye(4, dtype=K.dtype) + K[batches[:, :, None], batches[:, None, :]] / noise).logabsdet
    # P4_GATE §169: the batch maximizes 0.5 log det(I + K_BB / noise) over all C(12, 4) = 495 distinct batches.
    assert len(set(ids.tolist())) == 4
    assert abs(gain - float(gains.max())) <= 1e-10 * float(gains.max())
