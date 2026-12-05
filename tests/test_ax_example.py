import pytest

pytest.importorskip("ax")

from itertools import combinations
from pathlib import Path
import runpy

import torch


def test_ax_information_loop():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/ax_information_loop.py"))
    result = example["main"]()
    client, rounds, Xc = result["client"], result["rounds"], result["Xc"]
    data = client.summarize(trial_statuses=["completed"]).sort_values("trial_index")
    assert len(client.summarize()) == len(data) == 12
    initial = torch.linspace(0, 1, 6, dtype=torch.float64)[:, None]
    planned = torch.cat([initial] + [Xc[row["out"]["ids"]] for row in rounds])
    assert data["trial_index"].tolist() == list(range(12))
    assert torch.equal(torch.tensor(data["x"].tolist(), dtype=torch.float64), planned[:, 0])
    expected_y = torch.stack([torch.sin(6 * x) for x in planned[:, 0]])
    assert torch.equal(torch.tensor(data["y"].tolist(), dtype=torch.float64), expected_y)
    assert torch.equal(rounds[0]["X_train"], initial)
    assert torch.equal(rounds[1]["X_train"], torch.cat((initial, Xc[rounds[0]["out"]["ids"]])))

    def kernel(a, b):
        return torch.exp(-(a[:, None, 0] - b[None, :, 0]).square() / (2 * 0.2**2))

    subsets = torch.tensor(list(combinations(range(12), 3)))
    for r, row in enumerate(rounds, 1):
        X, K, out = row["X_train"], row["K"], row["out"]
        cross = kernel(Xc, X)
        reference = kernel(Xc, Xc) - cross @ torch.linalg.solve(
            kernel(X, X) + .01 * torch.eye(len(X), dtype=X.dtype), cross.mT)
        error = float((K - reference).abs().max())
        assert torch.allclose(K, reference, rtol=0, atol=1e-10), error
        gains = .5 * torch.linalg.slogdet(torch.eye(3, dtype=K.dtype) + K[subsets[:, :, None], subsets[:, None, :]] / .01).logabsdet
        best = float(gains.max())
        print("round", r, "max covariance error", error, "gain", out["gain"], "enumerated maximum", best)
        assert abs(best - out["gain"]) <= 1e-10, (best, out["gain"])
