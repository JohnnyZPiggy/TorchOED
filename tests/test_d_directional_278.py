"""Tests for one-sided directional derivative at degenerate D-optima (P12 gate §278)."""
import math
import pytest
import torch
from torchoed.solvers.approximate import approximate_design
from torchoed.solvers.differentiable import d_optimal_directional, d_optimal_layer

DT = torch.float64
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _f_275b(t: float | torch.Tensor) -> torch.Tensor:
    tt = t if isinstance(t, torch.Tensor) else torch.tensor(t, dtype=DT)
    s = (1.0 + tt) * _INV_SQRT2
    return torch.stack((torch.tensor([1.0, 0.0], dtype=DT), torch.tensor([0.0, 1.0], dtype=DT), torch.stack((s, s))))


def test_oracle_278b_signed_directions():
    F = _f_275b(0.0)
    dF = torch.tensor([[0.0, 0.0], [0.0, 0.0], [_INV_SQRT2, _INV_SQRT2]], dtype=DT)
    rp = d_optimal_directional(F, dF)
    assert torch.allclose(rp["dweights"], torch.tensor([-1.0, -1.0, 2.0], dtype=DT), atol=1e-12, rtol=0.0)
    assert torch.allclose(rp["dinformation"], torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=DT), atol=1e-12, rtol=0.0)
    assert rp["entering"] == [2]
    rm = d_optimal_directional(F, -dF)
    assert torch.allclose(rm["dweights"], torch.zeros(3, dtype=DT), atol=1e-12, rtol=0.0)
    assert torch.allclose(rm["dinformation"], torch.zeros((2, 2), dtype=DT), atol=1e-12, rtol=0.0)
    assert rm["entering"] == []


def test_reduction_275b_matches_autograd():
    t = torch.tensor(0.1, dtype=DT, requires_grad=True)
    M = d_optimal_layer(_f_275b(t))["information"]
    dM00 = float(torch.autograd.grad(M[0, 0], t, retain_graph=True)[0].item())
    dM01 = float(torch.autograd.grad(M[0, 1], t)[0].item())
    dF = torch.tensor([[0.0, 0.0], [0.0, 0.0], [_INV_SQRT2, _INV_SQRT2]], dtype=DT)
    res = d_optimal_directional(_f_275b(0.1), dF)
    assert abs(float(res["dinformation"][0, 0].item()) - dM00) <= 1e-7
    assert abs(float(res["dinformation"][0, 1].item()) - dM01) <= 1e-7
    assert abs(float(res["dinformation"][0, 0].item()) - 0.27723665939297776) <= 1e-7
    assert abs(float(res["dinformation"][0, 1].item()) - 0.8227633406070225) <= 1e-7


def test_independent_oracle_slsqp():
    np = pytest.importorskip("numpy")
    minimize = pytest.importorskip("scipy.optimize").minimize
    g = torch.Generator().manual_seed(2780)
    checked, nonempty = 0, 0
    for trial in range(40):
        if checked >= 15:
            break
        p = 2 if trial % 2 == 0 else 3
        F0 = torch.randn((2 * p + 3, p), generator=g, dtype=DT)
        w0 = approximate_design(F0, "D", tol=1e-12, max_iter=100_000)["weights"]
        if bool(((w0 > 0) & (w0 < 1e-3)).any()):
            continue
        R0 = torch.linalg.inv(F0.mT @ (w0[:, None] * F0))
        n_add = 1 + (trial % 2)
        extra = torch.randn((n_add, p), generator=g, dtype=DT)
        extra = extra * (p / ((extra @ R0) * extra).sum(1)).sqrt()[:, None]
        F = torch.cat((F0, extra), dim=0)
        dF = torch.randn(F.shape, generator=g, dtype=DT)
        if trial % 2 == 0:
            dF[-n_add:] = extra
        try:
            res = d_optimal_directional(F, dF)
        except ValueError:
            continue
        w = res["weights"]
        if res["min_eigenvalue"] < 1e-3 or bool(((w > 1e-10) & (w < 1e-3)).any()):
            continue
        S0 = res["active"]
        Fs, Gs, ws, R = F[S0], dF[S0], w[S0], torch.linalg.inv(res["information"])
        H = (Fs @ R @ Fs.mT).square().numpy()
        B = Gs.mT @ (ws[:, None] * Fs)
        B = B + B.mT
        b = (2.0 * ((Gs @ R) * Fs).sum(1) - ((Fs @ (R @ B @ R)) * Fs).sum(1)).numpy()
        bounds = [(None, None) if float(wi) > 1e-6 else (0.0, None) for wi in ws]
        sol = minimize(
            lambda u: 0.5 * float(u @ H @ u) - float(b @ u), np.zeros(len(b)),
            jac=lambda u: H @ u - b, bounds=bounds,
            constraints={"type": "eq", "fun": lambda u: float(u.sum()), "jac": lambda u: np.ones(len(b))},
            method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000},
        )
        assert sol.success or sol.status == 8
        u_got = res["dweights"][S0].numpy()
        assert float(np.linalg.norm(u_got - sol.x)) <= 1e-7 * max(float(np.linalg.norm(sol.x)), 1.0)
        checked += 1
        nonempty += int(bool(res["entering"]))
    assert checked == 15 and nonempty >= 4


def test_dependent_active_matrices_raises():
    F = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=DT)
    with pytest.raises(ValueError):
        d_optimal_directional(F, torch.zeros_like(F))
