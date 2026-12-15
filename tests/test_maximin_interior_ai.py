"""Tests for A/I maximin_design(method='interior') and fast local optima in box_maximin_design (#1915)."""
from __future__ import annotations

import math
import pytest
import torch

from torchoed import box_hessian_bounds, maximin_certificate, maximin_design
from torchoed.robust import box_maximin_design

D = torch.float64


def test_random_ai_interior_certifies_and_beats_fw():
    for idx in range(10):
        g = torch.Generator().manual_seed(1915 + idx)
        K = 2 + (idx % 6)
        p = 2 + (idx % 3)
        m = 10 + 3 * idx
        F = torch.randn(K, m, p, generator=g, dtype=D)
        crit = "A" if idx % 2 == 0 else "I"
        B = None
        if crit == "I":
            A = torch.randn(K, p, p, generator=g, dtype=D)
            B = A.mT @ A + 0.2 * torch.eye(p, dtype=D)
        res = maximin_design(F, crit, B=B, tol=1e-6, method="interior")
        assert res["reason"] == "certified" and res["iterations"] <= 30
        cert = maximin_certificate(F, res["weights"], crit, B=B, lam=res["lam"])
        assert abs(cert["ratio_bound"] - res["ratio_bound"]) <= 1e-12
        fw = maximin_design(F, crit, B=B, tol=1e-6, max_iter=300, method="frank_wolfe")
        assert res["worst_efficiency_lower"] >= fw["worst_efficiency_lower"] - 1e-9


def test_ai_interior_against_scipy_slsqp_oracle():
    opt = pytest.importorskip("scipy.optimize")
    np = pytest.importorskip("numpy")
    g = torch.Generator().manual_seed(162)
    K, m, p = 2, 12, 2
    F = torch.randn(K, m, p, generator=g, dtype=D)
    res = maximin_design(F, "A", tol=1e-8, method="interior")
    assert res["reason"] == "certified"
    local = maximin_certificate(F, res["weights"], "A", lam=res["lam"])["local_values"].numpy()
    F_np = F.numpy()

    def phi_grad(w_np):
        M = np.einsum("kmi,km,kmj->kij", F_np, np.broadcast_to(w_np, (K, m)), F_np)
        vals, grads = np.empty(K), np.empty((K, m))
        for k in range(K):
            H = np.linalg.inv(M[k] + 1e-15 * np.eye(p))
            R = F_np[k] @ H
            vals[k] = -np.trace(H) / local[k]
            grads[k] = (R * R).sum(axis=1) / local[k]
        return vals, grads

    cons = [{"type": "eq", "fun": lambda x: x[:m].sum() - 1.0, "jac": lambda x: np.concatenate([np.ones(m), [0.0]])}]
    for k in range(K):
        cons.append({
            "type": "ineq",
            "fun": lambda x, k=k: phi_grad(np.maximum(x[:m], 1e-15))[0][k] - x[m],
            "jac": lambda x, k=k: np.concatenate([phi_grad(np.maximum(x[:m], 1e-15))[1][k], [-1.0]]),
        })
    sol = opt.minimize(
        lambda x: -x[m], np.concatenate([np.full(m, 1.0 / m), [-10.0]]),
        jac=lambda x: np.concatenate([np.zeros(m), [-1.0]]), method="SLSQP",
        bounds=[(0.0, 1.0)] * m + [(None, None)], constraints=cons, options={"ftol": 1e-12, "maxiter": 300},
    )
    ref_eff = -1.0 / float(sol.x[m])
    assert abs(res["worst_efficiency_lower"] - ref_eff) <= 1e-5


def test_box_d_interior_logistic_and_emax():
    x1 = torch.linspace(-1.0, 1.0, 101, dtype=D)

    def f_log(th: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(th[0] + th[1] * x1)
        w = (p * (1.0 - p)).sqrt()
        return torch.stack((w, w * x1), dim=-1)

    r1 = box_maximin_design(
        f_log, lambda l, h: box_hessian_bounds("logistic", x1, l, h),
        torch.tensor([0.0, 1.0], dtype=D), torch.tensor([0.0, 3.0], dtype=D),
        eps=0.01, tol=1e-6, master="interior", whiten=True,
        metric_hessian_bounds=lambda l, h, c: box_hessian_bounds("logistic", x1, l, h, metric=c),
    )
    assert r1["reason"] == "certified"
    assert abs(math.exp(r1["lower"]) - 0.847053) <= 2e-5
    assert abs(math.exp(r1["upper"]) - 0.852745) <= 2e-5

    x2 = torch.linspace(0.0, 1.0, 101, dtype=D)

    def f_emax(th: torch.Tensor) -> torch.Tensor:
        bx = th[2] + x2
        return torch.stack((torch.ones_like(x2), x2 / bx, -th[1] * x2 / (bx * bx)), dim=-1)

    r2 = box_maximin_design(
        f_emax, lambda l, h: box_hessian_bounds("emax", x2, l, h),
        torch.tensor([0.0, 1.0, 0.1], dtype=D), torch.tensor([0.0, 1.0, 0.5], dtype=D),
        eps=0.01, tol=1e-6, master="interior", whiten=True,
        metric_hessian_bounds=lambda l, h, c: box_hessian_bounds("emax", x2, l, h, metric=c),
    )
    assert r2["reason"] == "certified"
    assert abs(math.exp(r2["lower"]) - 0.925627) <= 2e-5
    assert abs(math.exp(r2["upper"]) - 0.933914) <= 2e-5


def test_box_a_interior_michaelis_menten():
    x = torch.linspace(0.01, 1.0, 51, dtype=D)

    def f_mm(th: torch.Tensor) -> torch.Tensor:
        q = th[1] + x
        return torch.stack((x / q, -th[0] * x / (q * q)), dim=-1)

    res = box_maximin_design(
        f_mm, lambda l, h: box_hessian_bounds("michaelis_menten", x, l, h),
        torch.tensor([1.0, 1.0], dtype=D), torch.tensor([1.0, 2.0], dtype=D),
        criterion="A", eps=0.1, master="interior", max_boxes=32,
    )
    w = res["weights"]
    ks = torch.linspace(1.0, 2.0, 2000, dtype=D)
    q = ks[:, None] + x[None, :]
    F_all = torch.stack((x[None, :] / q, -x[None, :] / (q * q)), dim=-1)
    M = torch.einsum("kmi,m,kmj->kij", F_all, w, F_all)
    tr_inv = (M[:, 0, 0] + M[:, 1, 1]) / (M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1].square())
    i, j = torch.triu_indices(x.numel(), x.numel(), 1)
    norms = F_all.norm(dim=-1)
    cross = (F_all[:, i, 0] * F_all[:, j, 1] - F_all[:, i, 1] * F_all[:, j, 0]).abs()
    phi_2pt = ((norms[:, i] + norms[:, j]) / cross).square().min(dim=1).values
    min_log_eff = float((phi_2pt / tr_inv).log().min().item())
    assert res["lower"] <= min_log_eff + 1e-9
