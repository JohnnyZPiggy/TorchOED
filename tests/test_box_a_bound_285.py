import math
import time
import torch
import pytest

from torchoed.approximate import approximate_design
from torchoed.robust import box_a_bound, box_hessian_bounds, box_maximin_design


def _mm_features(x: torch.Tensor, b: torch.Tensor | float) -> torch.Tensor:
    bx = b + x
    return torch.stack([x / bx, -x / (bx * bx)], dim=-1)


def _mm_jac(x: torch.Tensor, b: float) -> torch.Tensor:
    bx = b + x
    return torch.stack([-x / (bx * bx), 2.0 * x / (bx**3)], dim=-1).unsqueeze(-1)


def _exp_features(x: torch.Tensor, b: float) -> torch.Tensor:
    e = torch.exp(-b * x)
    return torch.stack([e, -x * e], dim=-1)


def _exp_jac(x: torch.Tensor, b: float) -> torch.Tensor:
    e = torch.exp(-b * x)
    return torch.stack([-x * e, (x * x) * e], dim=-1).unsqueeze(-1)


def _grid_worst_log_eff(x: torch.Tensor, w: torch.Tensor, lo: float, hi: float, n: int, model: str = "mm") -> float:
    grid = torch.linspace(lo, hi, n, dtype=torch.float64)
    worst = float("inf")
    prev_w = None
    for b in grid.tolist():
        Ft = _mm_features(x, b) if model == "mm" else _exp_features(x, b)
        Mt = Ft.T @ (w[:, None] * Ft)
        phi_w = torch.linalg.inv(Mt).trace().item()
        opt = approximate_design(Ft, "A", tol=1e-12, initial_weights=prev_w)
        prev_w = opt["weights"]
        phi_star = -float(opt["value"])
        val = math.log(phi_star / phi_w)
        if val < worst:
            worst = val
    return worst


def test_box_a_bound_285_centre_exactness_and_validation() -> None:
    x = torch.arange(401, dtype=torch.float64) / 400.0
    b0 = 0.55
    F0 = _mm_features(x, b0)
    J0 = _mm_jac(x, b0)
    H = torch.zeros_like(x)
    w = torch.zeros_like(x)
    w[[55, 103, 400]] = 1.0 / 3.0
    opt = approximate_design(F0, "A", tol=1e-12)
    ref_w = opt["weights"]
    assert isinstance(ref_w, torch.Tensor)
    phi_star = -float(opt["value"])
    phi_w = torch.linalg.inv(F0.T @ (w[:, None] * F0)).trace().item()
    expected = math.log(phi_star / phi_w)
    res = box_a_bound(F0, J0, H, w, torch.zeros(1, dtype=torch.float64), reference_weights=ref_w, second_order=True)
    assert abs(res["l_a_second_order"] - expected) < 1e-9
    with pytest.raises(ValueError):
        box_a_bound(F0, J0, H, w, torch.zeros(1, dtype=torch.float64), second_order=False, hessian_metric=lambda C: H)


def test_box_a_bound_285_validity_30_boxes() -> None:
    g = torch.Generator().manual_seed(285)
    x = torch.linspace(0.05, 1.0, 25, dtype=torch.float64)
    for idx in range(30):
        is_mm = idx < 15
        b0 = (0.1 + 1.9 * torch.rand((), generator=g, dtype=torch.float64).item()) if is_mm else (0.5 + 2.5 * torch.rand((), generator=g, dtype=torch.float64).item())
        rel = 1e-3 + 0.199 * torch.rand((), generator=g, dtype=torch.float64).item()
        rb = b0 * rel
        lo, hi = b0 - rb, b0 + rb
        k_pts = int(torch.randint(3, 6, (1,), generator=g).item())
        pts = torch.randperm(x.numel(), generator=g)[:k_pts]
        raw = -torch.rand(k_pts, generator=g, dtype=torch.float64).clamp_min(1e-12).log()
        w = torch.zeros_like(x)
        w[pts] = raw / raw.sum()
        if is_mm:
            F0, J0 = _mm_features(x, b0), _mm_jac(x, b0)
            H = box_hessian_bounds("michaelis_menten", x, torch.tensor([1.0, lo], dtype=torch.float64), torch.tensor([1.0, hi], dtype=torch.float64))
        else:
            F0, J0 = _exp_features(x, b0), _exp_jac(x, b0)
            H = box_hessian_bounds("exp_decay", x, torch.tensor([1.0, lo], dtype=torch.float64), torch.tensor([1.0, hi], dtype=torch.float64))
        res = box_a_bound(F0, J0, H, w, torch.tensor([rb], dtype=torch.float64), second_order=True)
        if not math.isfinite(res["l_a_second_order"]):
            continue
        true_inf = _grid_worst_log_eff(x, w, lo, hi, 201, "mm" if is_mm else "exp")
        assert res["l_a_second_order"] <= true_inf + 1e-9


def test_box_a_bound_285_oracle_k4_to_k8() -> None:
    x = torch.arange(401, dtype=torch.float64) / 400.0
    b0 = 0.55
    F0, J0 = _mm_features(x, b0), _mm_jac(x, b0)
    w = torch.zeros_like(x)
    w[[55, 103, 400]] = 1.0 / 3.0
    ref_w = approximate_design(F0, "A", tol=1e-12)["weights"]
    assert isinstance(ref_w, torch.Tensor)
    for k in range(4, 9):
        rb = 0.45 / (2**k)
        b_lo = b0 - rb
        H = torch.hypot(2.0 * x / ((b_lo + x) ** 3), 6.0 * x / ((b_lo + x) ** 4))
        res = box_a_bound(F0, J0, H, w, torch.tensor([rb], dtype=torch.float64), reference_weights=ref_w, second_order=True)
        true_inf = _grid_worst_log_eff(x, w, b0 - rb, b0 + rb, 2001, "mm")
        assert math.isfinite(res["l_a_second_order"])
        assert res["l_a_second_order"] <= true_inf + 1e-9
        ratio = abs(res["l_a_second_order"] - true_inf) / abs(res["l_a_215"] - true_inf)
        assert ratio <= 0.25, (k, ratio, res["l_a_215"], res["l_a_second_order"], true_inf)


def test_box_maximin_design_a_whiten_285() -> None:
    x = torch.arange(1, 101, dtype=torch.float64) / 100.0
    lo = torch.tensor([0.5], dtype=torch.float64)
    hi = torch.tensor([0.6], dtype=torch.float64)

    def feat(th: torch.Tensor) -> torch.Tensor:
        return _mm_features(x, th[0])

    def hess(l_: torch.Tensor, h_: torch.Tensor) -> torch.Tensor:
        b_lo = l_[0]
        return torch.hypot(2.0 * x / ((b_lo + x) ** 3), 6.0 * x / ((b_lo + x) ** 4))

    t0 = time.perf_counter()
    res = box_maximin_design(feat, hess, lo, hi, criterion="A", eps=0.1, whiten=True, master="interior")
    elapsed = time.perf_counter() - t0
    assert elapsed <= 25.0, elapsed
    assert res["lower"] <= res["upper"]
    w = res["weights"]
    assert isinstance(w, torch.Tensor)
    worst = _grid_worst_log_eff(x, w, 0.5, 0.6, 2001, "mm")
    assert res["lower"] <= worst + 1e-9
