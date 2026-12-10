import math
import torch
import pytest

from torchoed.approximate import approximate_design
from torchoed.robust import box_a_bound, box_hessian_bounds


def _mm_features(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    bx = b + x
    return torch.stack([x / bx, -a * x / (bx * bx)], dim=-1)


def _mm_jac_ab(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    bx = b + x
    bx2 = bx * bx
    bx3 = bx2 * bx
    j_a = torch.stack([torch.zeros_like(x), -x / bx2], dim=-1)
    j_b = torch.stack([-x / bx2, 2.0 * a * x / bx3], dim=-1)
    return torch.stack([j_a, j_b], dim=-1)


def test_box_a_bound_oracle_215d() -> None:
    x = torch.arange(401, dtype=torch.float64) / 400.0
    b0 = 0.55
    F0 = _mm_features(x, 1.0, b0)
    bx = b0 + x
    J0 = torch.stack([-x / (bx * bx), 2.0 * x / (bx**3)], dim=-1).unsqueeze(-1)
    w = torch.zeros_like(x)
    w[[55, 103, 400]] = 1.0 / 3.0
    ref_w = approximate_design(F0, "A", tol=1e-12)["weights"]
    assert isinstance(ref_w, torch.Tensor)
    expected = {
        1: (0.733568, 42.953413, float("-inf")),
        2: (0.152650, 5.727164, float("-inf")),
        3: (0.060432, 1.913506, float("-inf")),
        4: (0.027691, 0.811871, -2.231307),
        5: (0.013329, 0.376357, -0.796004),
        6: (0.006547, 0.181427, -0.407240),
    }
    for k, (exp_E, exp_eta, exp_la) in expected.items():
        rb = 0.45 / (2**k)
        b_lo = b0 - rb
        H = torch.hypot(2.0 * x / ((b_lo + x) ** 3), 6.0 * x / ((b_lo + x) ** 4))
        res = box_a_bound(F0, J0, H, w, torch.tensor([rb], dtype=torch.float64), reference_weights=ref_w)
        assert abs(res["E"] - exp_E) < 1e-6, (k, res["E"], exp_E)
        assert abs(res["eta"] - exp_eta) < 1e-6, (k, res["eta"], exp_eta)
        if math.isinf(exp_la):
            assert res["l_a"] == float("-inf")
        else:
            assert abs(res["l_a"] - exp_la) < 1e-5, (k, res["l_a"], exp_la)


def test_box_a_bound_falsification_30_boxes() -> None:
    g = torch.Generator().manual_seed(215)
    x = torch.linspace(0.02, 1.0, 20, dtype=torch.float64)
    grid = torch.linspace(-1.0, 1.0, 11, dtype=torch.float64)
    finite_count = 0
    for _ in range(30):
        a0 = 0.5 + 1.5 * torch.rand((), generator=g, dtype=torch.float64).item()
        b0 = 0.2 + 1.8 * torch.rand((), generator=g, dtype=torch.float64).item()
        ra = a0 * (1e-3 + 0.049 * torch.rand((), generator=g, dtype=torch.float64).item())
        rb = b0 * (1e-3 + 0.049 * torch.rand((), generator=g, dtype=torch.float64).item())
        lo = torch.tensor([a0 - ra, b0 - rb], dtype=torch.float64)
        hi = torch.tensor([a0 + ra, b0 + rb], dtype=torch.float64)
        hw = torch.tensor([ra, rb], dtype=torch.float64)
        raw = -torch.rand(20, generator=g, dtype=torch.float64).clamp_min(1e-12).log()
        w = raw / raw.sum()
        F0 = _mm_features(x, a0, b0)
        J0 = _mm_jac_ab(x, a0, b0)
        H = box_hessian_bounds("michaelis_menten", x, lo, hi)
        res = box_a_bound(F0, J0, H, w, hw)
        if not math.isfinite(res["l_a"]):
            continue
        finite_count += 1
        min_log_eff = float("inf")
        prev_w = None
        for u in grid:
            a = a0 + ra * u.item()
            for v in grid:
                b = b0 + rb * v.item()
                Ft = _mm_features(x, a, b)
                Mt = Ft.T @ (w[:, None] * Ft)
                phi_w = torch.linalg.inv(Mt).trace().item()
                opt = approximate_design(Ft, "A", tol=1e-12, initial_weights=prev_w)
                prev_w = opt["weights"]
                phi_star = -float(opt["value"])
                log_eff = math.log(phi_star / phi_w)
                if log_eff < min_log_eff:
                    min_log_eff = log_eff
        assert res["l_a"] <= min_log_eff + 1e-9
    assert finite_count >= 5


def test_box_a_bound_exact_case_and_validation() -> None:
    F0 = torch.eye(2, dtype=torch.float64)
    J0 = torch.zeros(2, 2, 1, dtype=torch.float64)
    H = torch.zeros(2, dtype=torch.float64)
    w = torch.tensor([0.25, 0.75], dtype=torch.float64)
    ref = torch.tensor([0.5, 0.5], dtype=torch.float64)
    res = box_a_bound(F0, J0, H, w, torch.zeros(1, dtype=torch.float64), reference_weights=ref)
    assert abs(res["l_a"] - math.log(0.75)) < 1e-14
    with pytest.raises(ValueError):
        box_a_bound(F0, J0, H, torch.tensor([1.0, 0.0], dtype=torch.float64), torch.zeros(1, dtype=torch.float64))
