import math
import torch
from torchoed import approximate_design, box_lower_bound


def _mm_features(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    bx = b + x
    return torch.stack([x / bx, -a * x / (bx * bx)], dim=-1)


def _mm_jacobian(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    bx = b + x
    z = torch.zeros_like(x)
    j1 = torch.stack([z, -x / (bx * bx)], dim=-1)
    j2 = torch.stack([-x / (bx * bx), 2.0 * a * x / (bx**3)], dim=-1)
    return torch.stack([j1, j2], dim=-2)


def test_box_lower_bound_hand_oracle():
    F0 = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    J0 = torch.tensor([[[1.0]], [[0.0]]], dtype=torch.float64)
    H = torch.zeros(2, dtype=torch.float64)
    w = torch.tensor([0.5, 0.5], dtype=torch.float64)
    hw = torch.tensor([0.1], dtype=torch.float64)
    res = box_lower_bound(F0, J0, H, w, hw, b0=math.log(4.0))
    expected = math.log(2.395 / 4.0) - math.log(1.084)
    assert math.isclose(res["epsilon"], 0.042, abs_tol=1e-12)
    assert math.isclose(res["kappa"], 0.084, abs_tol=1e-12)
    for k in ("lower", "relative", "absolute"):
        assert math.isclose(res[k], expected, abs_tol=1e-12)


def test_box_lower_bound_zero_width_mm():
    x = torch.arange(1, 13, dtype=torch.float64) / 12.0
    F0 = _mm_features(x, 1.0, 1.0)
    J0 = _mm_jacobian(x, 1.0, 1.0)
    H = torch.zeros(12, dtype=torch.float64)
    w = torch.zeros(12, dtype=torch.float64)
    w[3] = 0.5  # x = 4/12 = 1/3
    w[11] = 0.5  # x = 12/12 = 1
    hw = torch.zeros(2, dtype=torch.float64)
    res = box_lower_bound(F0, J0, H, w, hw, b0=-12.0 * math.log(2.0))
    assert math.isclose(res["epsilon"], 0.0, abs_tol=1e-12)
    assert math.isclose(res["kappa"], 0.0, abs_tol=1e-12)
    assert math.isclose(res["lower"], 0.0, abs_tol=1e-12)
    assert box_lower_bound(F0, J0, H, w, hw)["lower"] <= 0.0 + 1e-12


def test_box_lower_bound_validity_mm():
    x = 0.05 * torch.arange(1, 21, dtype=torch.float64)
    w = torch.full((20,), 1.0 / 20.0, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    rel_beats_abs = 0
    for _ in range(20):
        a0 = 0.5 + 1.5 * torch.rand((), generator=g, dtype=torch.float64).item()
        b0 = 0.1 + 0.9 * torch.rand((), generator=g, dtype=torch.float64).item()
        ha = 10.0 ** (-3.0 + 1.5 * torch.rand((), generator=g, dtype=torch.float64).item())
        hb = min(10.0 ** (-3.0 + 1.5 * torch.rand((), generator=g, dtype=torch.float64).item()), max(b0 - 0.051, 1e-4))
        b_lo, a_hi = b0 - hb, a0 + ha
        bx = b_lo + x
        H = torch.sqrt((2.0 * x / (bx**3)) ** 2 + 2.0 * (2.0 * x / (bx**3)) ** 2 + (6.0 * a_hi * x / (bx**4)) ** 2)
        res = box_lower_bound(_mm_features(x, a0, b0), _mm_jacobian(x, a0, b0), H, w, torch.tensor([ha, hb], dtype=torch.float64))
        assert res["lower"] >= max(res["relative"], res["absolute"]) - 1e-15
        if res["relative"] > res["absolute"]:
            rel_beats_abs += 1
        a_grid = torch.linspace(a0 - ha, a0 + ha, 11, dtype=torch.float64)
        b_grid = torch.linspace(b0 - hb, b0 + hb, 11, dtype=torch.float64)
        min_l = math.inf
        for a_val in a_grid.tolist():
            for b_val in b_grid.tolist():
                F = _mm_features(x, a_val, b_val)
                M = F.T @ (w[:, None] * F)
                v = approximate_design(F, "D", tol=1e-9)["value"]
                min_l = min(min_l, 0.5 * (torch.linalg.slogdet(M).logabsdet.item() - v))
        assert res["lower"] <= min_l + 1e-12
    assert rel_beats_abs >= 1
