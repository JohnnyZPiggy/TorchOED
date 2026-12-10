"""Tests for §202 whitened box_affine_bound and box_maximin_design(whiten=True) (#1414)."""

import torch

from torchoed import approximate_design, box_hessian_bounds
from torchoed.robust import box_affine_bound, box_maximin_design


def _model_features(model: str, x: torch.Tensor):
    def features(theta: torch.Tensor) -> torch.Tensor:
        a, b = theta[0], theta[1]
        if model == "michaelis_menten":
            bx = b + x
            return torch.stack((x / bx, -a * x / (bx * bx)), dim=1)
        eb = torch.exp(-b * x)
        return torch.stack((eb, -a * x * eb), dim=1)
    return features


def test_whitened_dominance_and_grid_oracle():
    gen = torch.Generator().manual_seed(2021414)
    x = torch.linspace(0.05, 1.0, 30, dtype=torch.float64)
    grid_t = torch.linspace(-1.0, 1.0, 13, dtype=torch.float64)
    ga, gb = torch.meshgrid(grid_t, grid_t, indexing="ij")
    offsets = torch.stack((ga.reshape(-1), gb.reshape(-1)), dim=1)
    n_finite = 0
    for idx in range(20):
        model = "michaelis_menten" if idx % 2 == 0 else "exp_decay"
        features = _model_features(model, x)
        a0 = 0.5 + 1.5 * float(torch.rand((), generator=gen, dtype=torch.float64))
        b0 = 0.2 + 1.8 * float(torch.rand((), generator=gen, dtype=torch.float64))
        c = torch.tensor([a0, b0], dtype=torch.float64)
        rel = 1e-3 + 0.049 * torch.rand((2,), generator=gen, dtype=torch.float64)
        hw = c * rel
        lo, hi = c - hw, c + hw
        u = torch.rand((30,), generator=gen, dtype=torch.float64).clamp(min=1e-6)
        w = -u.log()
        w = w / w.sum()
        F0 = features(c)
        J0 = torch.func.jacrev(features)(c)
        H = box_hessian_bounds(model, x, lo, hi)
        b_plain = box_affine_bound(F0, J0, H, w, hw, whiten=False)
        b_white = box_affine_bound(F0, J0, H, w, hw, whiten=True)
        if b_plain["mu"] > 0.0:
            lam_min = float(torch.linalg.eigvalsh(F0.T @ (w[:, None] * F0))[0])
            assert b_white["lower"] >= b_plain["lower"] - 1e-12
            assert b_white["mu"] >= b_plain["mu"] / lam_min - 1e-12
        if b_white["mu"] > 0.0:
            n_finite += 1
            min_l = float("inf")
            for off in offsets:
                th = c + off * hw
                Ft = features(th)
                Mw = Ft.T @ (w[:, None] * Ft)
                ld_w = float(torch.linalg.slogdet(Mw).logabsdet)
                phi = float(approximate_design(Ft, "D", tol=1e-12)["value"])
                min_l = min(min_l, 0.5 * (ld_w - phi))
            assert b_white["lower"] <= min_l + 1e-9
    assert n_finite >= 10


def test_default_unchanged_and_box_maximin_whiten():
    x = torch.arange(1, 21, dtype=torch.float64) / 20.0
    features = _model_features("michaelis_menten", x)
    lo = torch.tensor([1.0, 0.5], dtype=torch.float64)
    hi = torch.tensor([1.0, 1.0], dtype=torch.float64)
    c, hw = 0.5 * (lo + hi), 0.5 * (hi - lo)
    w = torch.full((20,), 1.0 / 20.0, dtype=torch.float64)
    F0 = features(c)
    J0 = torch.func.jacrev(features)(c)
    H = box_hessian_bounds("michaelis_menten", x, lo, hi)
    r_def = box_affine_bound(F0, J0, H, w, hw)
    r_false = box_affine_bound(F0, J0, H, w, hw, whiten=False)
    assert r_def == r_false

    h_bounds = lambda a, b: box_hessian_bounds("michaelis_menten", x, a, b)
    res_plain = box_maximin_design(features, h_bounds, lo, hi, eps=0.1, tol=1e-3, whiten=False)
    res_white = box_maximin_design(features, h_bounds, lo, hi, eps=0.1, tol=1e-3, whiten=True)
    assert res_white["reason"] == "certified"
    assert res_white["boxes"] <= res_plain["boxes"]
