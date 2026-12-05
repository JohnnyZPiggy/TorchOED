import pytest

pytest.importorskip("botorch")

from itertools import combinations
from pathlib import Path
import runpy

import torch


def test_botorch_information_batch():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/botorch_information_batch.py"))
    result = example["main"]()
    K, noise, X, Xc, out = (result[k] for k in ("K", "noise", "X", "Xc", "out"))
    def kernel(a, b):
        return torch.exp(-(a[:, None, 0] - b[None, :, 0]).square() / (2 * 0.2**2))
    cross = kernel(Xc, X)
    reference = kernel(Xc, Xc) - cross @ torch.linalg.solve(
        kernel(X, X) + noise * torch.eye(len(X), dtype=X.dtype), cross.mT)
    error = float((K - reference).abs().max())
    print("max posterior covariance error", error)
    assert torch.allclose(K, reference, rtol=0, atol=1e-10), error
    ids = out["ids"]
    eye = torch.eye(3, dtype=K.dtype)
    gain = float(0.5 * torch.linalg.slogdet(eye + K[ids][:, ids] / noise).logabsdet)
    assert abs(gain - out["gain"]) <= 1e-12
    subsets = torch.tensor(list(combinations(range(len(K)), 3)))
    gains = 0.5 * torch.linalg.slogdet(eye + K[subsets[:, :, None], subsets[:, None, :]] / noise).logabsdet
    best = float(gains.max())
    print("selected gain", gain, "enumerated maximum", best)
    assert abs(best - out["gain"]) <= 1e-10, (best, out["gain"])
