import math
from pathlib import Path
import runpy

import torch


def test_maximin_rounding_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/maximin_rounding.py"), run_name="example")
    data = example["main"]()
    F, w, result = data["F"], data["weights"], data["result"]
    expected_counts = {4: [1, 1, 1, 1], 6: [2, 2, 1, 1]}
    expected_bound = {(4, "D"): math.sqrt(15) / 6, (4, "A"): 10 / 27, (6, "D"): 2 / 3, (6, "A"): 4 / 9}
    for (n, criterion), exact in expected_bound.items():
        out = result[(n, criterion)]
        assert out["counts"].tolist() == expected_counts[n]
        assert exact * (1 - 1e-8) <= out["ratio_bound"] <= exact + 1e-12
        x = out["counts"].to(torch.float64) / n
        Mw = [Fj.T @ torch.diag(w) @ Fj for Fj in F]
        Mx = [Fj.T @ torch.diag(x) @ Fj for Fj in F]
        if criterion == "D":
            r_dense = math.exp(min((torch.linalg.slogdet(a).logabsdet - torch.linalg.slogdet(b).logabsdet).item() / 2 for a, b in zip(Mx, Mw)))
        else:
            r_dense = min((torch.trace(torch.linalg.inv(b)) / torch.trace(torch.linalg.inv(a))).item() for a, b in zip(Mx, Mw))
        assert abs(out["r"] - r_dense) <= 1e-12
