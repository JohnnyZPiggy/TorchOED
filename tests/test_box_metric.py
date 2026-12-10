"""Tests for §204 metric Hessian bounds and whitened box_maximin_design (#1428)."""

import math
import pytest
import torch

from torchoed import approximate_design, box_hessian_bounds
from torchoed.robust import box_affine_bound, box_maximin_design


def _features(model: str, x: torch.Tensor):
    def fn(theta: torch.Tensor) -> torch.Tensor:
        a, b = theta[0], theta[1]
        if model == "michaelis_menten":
            bx = b + x
            return torch.stack((x / bx, -a * x / (bx * bx)), dim=1)
        eb = torch.exp(-b * x)
        return torch.stack((eb, -a * x * eb), dim=1)
    return fn


def test_section_204_oracle_and_singleton():
    x_sup = torch.tensor([55.0, 103.0, 400.0], dtype=torch.float64) / 400.0
    F0 = _features("michaelis_menten", x_sup)(torch.tensor([1.0, 0.55], dtype=torch.float64))
    C = torch.linalg.inv((F0.T @ F0) / 3.0)
    lam_max_sqrt = math.sqrt(float(torch.linalg.eigvalsh(C)[-1]))
    rows = [
        (0.0, 0.05625, 0.1375, 36.8221505793, 0.6378301955),
        (0.0, 0.05625, 0.2575, 34.0576344430, 0.6170474979),
        (0.0, 0.05625, 1.0, 9.02966893086, 0.5435185117),
        (0.05, 0.05625, 0.1375, 38.7863123311, 0.6433765409),
        (0.05, 0.05625, 0.2575, 35.8390128213, 0.6230045128),
        (0.05, 0.05625, 1.0, 9.34575435111, 0.5467059754),
        (0.1, 0.028125, 0.1375, 34.1383649351, 0.6437049503),
        (0.1, 0.028125, 0.2575, 32.4281091954, 0.6241866033),
        (0.1, 0.028125, 1.0, 9.02077147099, 0.5487551112),
    ]
    for ra, rb, xv, exp_hp, exp_rat in rows:
        lo = torch.tensor([1.0 - ra, 0.55 - rb], dtype=torch.float64)
        hi = torch.tensor([1.0 + ra, 0.55 + rb], dtype=torch.float64)
        xt = torch.tensor([xv], dtype=torch.float64)
        hp = float(box_hessian_bounds("michaelis_menten", xt, lo, hi, metric=C)[0])
        h_raw = float(box_hessian_bounds("michaelis_menten", xt, lo, hi)[0])
        assert hp == pytest.approx(exp_hp, rel=1e-9)
        assert hp / (lam_max_sqrt * h_raw) == pytest.approx(exp_rat, rel=1e-8)
    one = torch.tensor([1.0], dtype=torch.float64)
    hp_s = float(box_hessian_bounds("michaelis_menten", one, torch.ones(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64), metric=torch.eye(2, dtype=torch.float64))[0])
    assert hp_s * hp_s == pytest.approx(21.0 / 64.0, rel=1e-14)


def test_autograd_validity_oracle():
    gen = torch.Generator().manual_seed(2041428)
    ang = torch.linspace(0.0, 2.0 * math.pi, 361, dtype=torch.float64)[:-1]
    U = torch.stack((torch.cos(ang), torch.sin(ang)), dim=1)
    grid_t = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
    ga, gb = torch.meshgrid(grid_t, grid_t, indexing="ij")
    G01 = torch.stack((ga.reshape(-1), gb.reshape(-1)), dim=1)
    for model in ("michaelis_menten", "exp_decay"):
        for case in range(20):
            a0 = 0.5 + 1.5 * float(torch.rand((), generator=gen, dtype=torch.float64))
            b0 = 0.2 + 1.8 * float(torch.rand((), generator=gen, dtype=torch.float64))
            c = torch.tensor([a0, b0], dtype=torch.float64)
            hw = c * (1e-3 + 0.299 * torch.rand((2,), generator=gen, dtype=torch.float64))
            lo, hi = c - hw, c + hw
            A = torch.randn((2, 2), generator=gen, dtype=torch.float64)
            C = A.T @ A + 0.1 * torch.eye(2, dtype=torch.float64)
            ev, V = torch.linalg.eigh(C)
            W = (V * ev.sqrt()) @ V.T
            x = 1e-3 + 0.999 * torch.rand((10,), generator=gen, dtype=torch.float64)
            hp = box_hessian_bounds(model, x, lo, hi, metric=C)
            h_raw = box_hessian_bounds(model, x, lo, hi)
            assert bool((hp <= math.sqrt(float(ev[-1])) * h_raw * (1.0 + 1e-12)).all())
            thetas = lo[None, :] + G01 * (hi - lo)[None, :]
            fn = _features(model, x)
            hess = torch.func.vmap(torch.func.hessian(fn))(thetas)  # (441, 10, 2, 2, 2)
            if case == 0:
                h_ref0 = torch.autograd.functional.hessian(lambda t: fn(t)[0, 0], thetas[0])
                h_ref1 = torch.autograd.functional.hessian(lambda t: fn(t)[0, 1], thetas[0])
                assert torch.allclose(hess[0, 0, 0], h_ref0, atol=1e-14, rtol=1e-13)
                assert torch.allclose(hess[0, 0, 1], h_ref1, atol=1e-14, rtol=1e-13)
            quad = torch.einsum("gikab,ua,ub->giku", hess, U, U)
            wnorm = torch.einsum("jk,giku->giju", W, quad).norm(dim=2).amax(dim=(0, 2))
            assert bool((wnorm <= hp * (1.0 + 1e-12)).all())


def test_bound_ordering_and_validity():
    gen = torch.Generator().manual_seed(2040003)
    x = torch.linspace(0.05, 1.0, 30, dtype=torch.float64)
    fn = _features("michaelis_menten", x)
    grid_t = torch.linspace(-1.0, 1.0, 13, dtype=torch.float64)
    ga, gb = torch.meshgrid(grid_t, grid_t, indexing="ij")
    offsets = torch.stack((ga.reshape(-1), gb.reshape(-1)), dim=1)
    n_finite = 0
    for _ in range(10):
        c = torch.tensor([0.5 + 1.5 * float(torch.rand((), generator=gen, dtype=torch.float64)),
                          0.2 + 1.8 * float(torch.rand((), generator=gen, dtype=torch.float64))], dtype=torch.float64)
        hw = c * (1e-3 + 0.049 * torch.rand((2,), generator=gen, dtype=torch.float64))
        lo, hi = c - hw, c + hw
        u = torch.rand((30,), generator=gen, dtype=torch.float64).clamp(min=1e-6)
        w = -u.log()
        w = w / w.sum()
        F0, J0 = fn(c), torch.func.jacrev(fn)(c)
        H = box_hessian_bounds("michaelis_menten", x, lo, hi)
        b_w = box_affine_bound(F0, J0, H, w, hw, whiten=True)
        b_m = box_affine_bound(F0, J0, H, w, hw, whiten=True,
                               hessian_metric=lambda C: box_hessian_bounds("michaelis_menten", x, lo, hi, metric=C))
        if math.isfinite(b_w["lower"]):
            assert b_m["lower"] >= b_w["lower"] - 1e-12
        if math.isfinite(b_m["lower"]):
            n_finite += 1
            min_l = min(
                0.5 * (float(torch.linalg.slogdet(Ft.T @ (w[:, None] * Ft)).logabsdet)
                       - float(approximate_design(Ft, "D", tol=1e-12)["value"]))
                for Ft in (fn(c + off * hw) for off in offsets)
            )
            assert b_m["lower"] <= min_l + 1e-9
    assert n_finite >= 3


def test_box_maximin_and_errors():
    x = torch.arange(1, 21, dtype=torch.float64) / 20.0
    fn = _features("michaelis_menten", x)
    lo, hi = torch.tensor([1.0, 0.5], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)
    hb = lambda a, b: box_hessian_bounds("michaelis_menten", x, a, b)
    mhb = lambda a, b, C: box_hessian_bounds("michaelis_menten", x, a, b, metric=C)
    res_w = box_maximin_design(fn, hb, lo, hi, eps=0.1, tol=1e-3, whiten=True)
    res_m = box_maximin_design(fn, hb, lo, hi, eps=0.1, tol=1e-3, whiten=True, metric_hessian_bounds=mhb)
    assert res_m["reason"] == "certified"
    assert res_m["boxes"] <= res_w["boxes"]
    with pytest.raises(ValueError):
        box_hessian_bounds("emax", x, torch.tensor([0.0, 1.0, 0.5], dtype=torch.float64),
                           torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64), metric=torch.eye(2, dtype=torch.float64))
    with pytest.raises(ValueError):
        box_hessian_bounds("michaelis_menten", x, lo, hi, metric=torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64))
    c, hw = 0.5 * (lo + hi), 0.5 * (hi - lo)
    w = torch.full((20,), 0.05, dtype=torch.float64)
    with pytest.raises(ValueError):
        box_affine_bound(fn(c), torch.func.jacrev(fn)(c), hb(lo, hi), w, hw, whiten=False,
                         hessian_metric=lambda C: mhb(lo, hi, C))
    with pytest.raises(ValueError):
        box_maximin_design(fn, hb, lo, hi, whiten=False, metric_hessian_bounds=mhb)
