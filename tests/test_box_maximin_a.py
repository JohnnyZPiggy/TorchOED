import math
import time
import pytest
import torch

from torchoed.approximate import approximate_design
from torchoed.robust import box_maximin_design


def _mm_features_b(x: torch.Tensor):
    def features(theta: torch.Tensor) -> torch.Tensor:
        b = theta[0]
        bx = b + x
        return torch.stack([x / bx, -x / (bx * bx)], dim=-1)

    return features


def _mm_hess_b(x: torch.Tensor):
    def hess(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        bx = lo[0] + x
        return torch.hypot(2.0 * x / (bx**3), 6.0 * x / (bx**4))

    return hess


def test_box_maximin_design_a_bruteforce_oracle() -> None:
    x = torch.linspace(0.05, 1.0, 40, dtype=torch.float64)
    lo = torch.tensor([0.3], dtype=torch.float64)
    hi = torch.tensor([0.8], dtype=torch.float64)
    t0 = time.perf_counter()
    res = box_maximin_design(_mm_features_b(x), _mm_hess_b(x), lo, hi, criterion="A", eps=0.5, tol=1e-2)
    dt = time.perf_counter() - t0
    assert res["reason"] == "certified", res
    assert float(res["upper"]) - float(res["lower"]) <= 0.5 + 1e-12
    w = res["weights"]
    assert isinstance(w, torch.Tensor)
    b_grid = torch.linspace(0.3, 0.8, 201, dtype=torch.float64)
    min_log_eff = float("inf")
    prev_w = None
    feat = _mm_features_b(x)
    for b in b_grid:
        Ft = feat(b.unsqueeze(0))
        Mt = Ft.T @ (w[:, None] * Ft)
        phi_w = torch.linalg.inv(Mt).trace().item()
        opt = approximate_design(Ft, "A", tol=1e-12, initial_weights=prev_w)
        prev_w = opt["weights"]
        phi_star = -float(opt["value"])
        le = math.log(phi_star / phi_w)
        if le < min_log_eff:
            min_log_eff = le
    assert float(res["lower"]) <= min_log_eff <= float(res["upper"]) + 1e-9
    print(f"OBSERVED test1: boxes={res['boxes']} rounds={res['rounds']} lower={res['lower']:.6f} min_grid={min_log_eff:.6f} upper={res['upper']:.6f} time={dt:.3f}s")


def test_box_maximin_design_d_unchanged_and_validation() -> None:
    x = torch.linspace(0.05, 1.0, 20, dtype=torch.float64)
    lo = torch.tensor([0.5], dtype=torch.float64)
    hi = torch.tensor([0.7], dtype=torch.float64)
    r1 = box_maximin_design(_mm_features_b(x), _mm_hess_b(x), lo, hi, eps=0.2)
    r2 = box_maximin_design(_mm_features_b(x), _mm_hess_b(x), lo, hi, criterion="D", eps=0.2)
    assert torch.equal(r1["weights"], r2["weights"])
    assert r1["lower"] == r2["lower"] and r1["upper"] == r2["upper"] and r1["boxes"] == r2["boxes"] and r1["rounds"] == r2["rounds"]
    with pytest.raises(ValueError):
        box_maximin_design(_mm_features_b(x), _mm_hess_b(x), lo, hi, criterion="A", whiten=True)
    with pytest.raises(ValueError):
        box_maximin_design(_mm_features_b(x), _mm_hess_b(x), lo, hi, criterion="A", metric_hessian_bounds=lambda a, b, c: torch.zeros(20, dtype=torch.float64))
    with pytest.raises(ValueError):
        box_maximin_design(_mm_features_b(x), _mm_hess_b(x), lo, hi, criterion="I")
