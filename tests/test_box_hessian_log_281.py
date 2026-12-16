"""Tests for §281 log-parameter box Hessian bounds (#1960)."""
import math
import pytest
import torch

from torchoed import box_hessian_bounds
from torchoed.robust import box_maximin_design

DT = torch.float64


def _norm_feat(model: str, x: float, th: torch.Tensor) -> torch.Tensor:
    if model == "michaelis_menten_log":
        s = torch.sigmoid(math.log(x) - th[1])
        return torch.stack((s, -s * (1.0 - s)))
    if model == "emax_log":
        s = torch.sigmoid(math.log(x) - th[2])
        return torch.stack((torch.ones_like(s), s, -s * (1.0 - s)))
    z = x * torch.exp(th[1])
    ez = torch.exp(-z)
    return torch.stack((ez, -z * ez))


def test_oracle_281_e():
    x = torch.tensor([0.5], dtype=DT)
    lo, hi = torch.tensor([1.0, -1.0], dtype=DT), torch.tensor([1.0, 0.0], dtype=DT)
    h_id = float(box_hessian_bounds("michaelis_menten_log", x, lo, hi, metric=torch.eye(2, dtype=DT)).item())
    assert abs(h_id - 0.125) / 0.125 <= 2e-8
    C = torch.tensor([[2.0, -1.0], [-1.0, 3.0]], dtype=DT)
    h_c = float(box_hessian_bounds("michaelis_menten_log", x, lo, hi, metric=C).item())
    assert abs(h_c - 0.224563886299708) / 0.224563886299708 <= 2e-8


@pytest.mark.parametrize("model", ["michaelis_menten_log", "emax_log", "exp_decay_log"])
def test_autograd_grid_oracle_and_zero(model: str):
    d = 3 if model == "emax_log" else 2
    g = torch.Generator().manual_seed(281 + d + (10 if model == "exp_decay_log" else 0))
    assert float(box_hessian_bounds(model, torch.tensor([0.0], dtype=DT),
                                    torch.zeros(d, dtype=DT), torch.ones(d, dtype=DT)).item()) == 0.0
    for _ in range(30):
        xv = float(torch.empty(1, dtype=DT).uniform_(0.05, 5.0, generator=g).item())
        lo_p = float(torch.empty(1, dtype=DT).uniform_(-2.5, 1.5, generator=g).item())
        hi_p = lo_p + float(torch.empty(1, dtype=DT).uniform_(0.1, 2.5, generator=g).item())
        lo = torch.tensor(([0.0, 1.0, lo_p] if d == 3 else [1.0, lo_p]), dtype=DT)
        hi = torch.tensor(([0.0, 1.0, hi_p] if d == 3 else [1.0, hi_p]), dtype=DT)
        A = torch.randn((d, d), dtype=DT, generator=g)
        C = A.T @ A + 0.2 * torch.eye(d, dtype=DT)
        bound = float(box_hessian_bounds(model, torch.tensor([xv], dtype=DT), lo, hi, metric=C).item())
        grid = torch.linspace(lo_p, hi_p, 2001, dtype=DT)
        # Autograd second derivative along the nonlinear parameter matches §281 (c) rank-1 Hessian.
        th0 = lo.clone()
        th0[-1] = grid[0]
        H0 = torch.autograd.functional.hessian(lambda t: _norm_feat(model, xv, t)[0], th0)
        assert float(H0[:-1, :].abs().max().item()) == 0.0
        # Vectorized second derivative via finite-grid autograd on scalar parameter p.
        p_t = grid.clone().requires_grad_(True)
        if model in ("michaelis_menten_log", "emax_log"):
            s = torch.sigmoid(math.log(xv) - p_t)
            f1, f2 = s, -s * (1.0 - s)
        else:
            z = xv * torch.exp(p_t)
            ez = torch.exp(-z)
            f1, f2 = ez, -z * ez
        d2_1 = torch.autograd.grad(torch.autograd.grad(f1.sum(), p_t, create_graph=True, retain_graph=True)[0].sum(), p_t, retain_graph=True)[0]
        d2_2 = torch.autograd.grad(torch.autograd.grad(f2.sum(), p_t, create_graph=True)[0].sum(), p_t)[0]
        V = torch.stack((d2_1, d2_2), dim=1)
        C2 = C[-2:, -2:]
        gmax = float(torch.sqrt(((V @ C2) * V).sum(dim=1).clamp(min=0.0)).max().item())
        assert bound >= gmax and bound <= gmax * (1.0 + 1e-4) + 1e-15


def test_mm_log_fewer_boxes_than_linear_k():
    # K in [0.1, 1]: linear-K run in reports/p9-box-interior used 92 boxes; log-parameter run certifies in far fewer.
    x = torch.arange(1, 201, dtype=DT) / 200.0
    lo, hi = torch.tensor([1.0, math.log(0.1)], dtype=DT), torch.tensor([1.0, math.log(1.0)], dtype=DT)
    def feats(th):
        s = x / (x + torch.exp(th[1]))
        return torch.stack((s, -s * (1.0 - s)), dim=1)
    r = box_maximin_design(
        feats, lambda l, h: box_hessian_bounds("michaelis_menten_log", x, l, h),
        lo, hi, eps=0.005, tol=1e-6, max_boxes=16384, master="interior", whiten=True,
        metric_hessian_bounds=lambda l, h, c: box_hessian_bounds("michaelis_menten_log", x, l, h, metric=c),
    )
    assert r["reason"] == "certified" and r["boxes"] < 92  # log-K boxes << 92 (linear-K reference)
