"""Tests for P15 gate §264 robust (maximin over scenarios) D-A design."""

import math

import pytest
import torch

from torchoed.solvers.compound import robust_compound_design


def _oracle_setup() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    v = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 4.0]], dtype=torch.float64)
    ld1, ld2 = math.log(4.0 / 27.0) / 3.0, math.log(16.0 / 27.0) / 3.0
    la1, la2 = -math.log(8.0), -math.log(49.0 / 8.0)
    refs = torch.tensor([[[ld1, ld1], [la1, la1]], [[ld2, ld2], [la2, la2]]], dtype=torch.float64)
    return F, v, refs


def test_oracle_264c_half():
    F, v, refs = _oracle_setup()
    res = robust_compound_design(F, v, 0.5, references=refs, tol=1e-9, max_iter=20_000)
    w_ref = torch.tensor([0.29846629197562172, 0.48866705539875060, 0.21286665262562768], dtype=torch.float64)
    assert float((res["weights"] - w_ref).abs().max().item()) <= 1e-6
    assert abs(res["value"] - (-0.047852938781237915)) <= 1e-8
    assert res["gap"] <= 1e-6
    assert float(res["pi_A"][1].item()) >= 1.0 - 1e-6


def test_oracle_264c_endpoints():
    F, v, refs = _oracle_setup()
    rd = robust_compound_design(F, v, 1.0, references=refs, tol=1e-9, max_iter=20_000)
    assert float((rd["weights"] - torch.full((3,), 1.0 / 3.0, dtype=torch.float64)).abs().max().item()) <= 1e-6
    assert rd["gap"] >= 0.0 - rd["value"] - 1e-12

    ra = robust_compound_design(F, v, 0.0, references=refs, tol=1e-7, max_iter=20_000)
    w_a = torch.tensor([15.0 / 56.0, 30.0 / 56.0, 11.0 / 56.0], dtype=torch.float64)
    val_a = -math.log(56.0 / 55.0)
    assert float((ra["weights"] - w_a).abs().max().item()) <= 1e-3
    assert abs(float(ra["objectives"][1].item()) - val_a) <= 1e-6
    assert ra["gap"] >= val_a - ra["value"] - 1e-12


def test_certificate_validity_vs_slsqp():
    scipy_opt = pytest.importorskip("scipy.optimize")
    np = pytest.importorskip("numpy")

    for seed in range(5):
        g = torch.Generator().manual_seed(2640 + seed)
        F = torch.randn(8, 3, generator=g, dtype=torch.float64)
        v = torch.exp(0.5 * torch.randn(3, 8, generator=g, dtype=torch.float64))
        lam = (0.2, 0.5, 0.8)[seed % 3]
        F_np, v_np = F.numpy(), v.numpy()

        # Reference scenario optima via robust_compound_design's own references=None upper constants
        # Wait: compute independent L^s upper bounds via SLSQP on each scenario so oracle is 100% independent
        from torchoed.solvers.approximate import approximate_design
        L_D, L_A = np.zeros(3), np.zeros(3)
        for s in range(3):
            Fs = v[s].sqrt()[:, None] * F
            rd = approximate_design(Fs, "D", tol=1e-12)
            Md = (Fs * rd["weights"][:, None]).T @ Fs
            Ld = torch.linalg.cholesky(0.5 * (Md + Md.T))
            L_D[s] = float(2.0 * Ld.diagonal().log().sum().item() / 3.0) - math.log(float(rd["efficiency_bound"]))
            ra = approximate_design(Fs, "A", tol=1e-12)
            Ma = (Fs * ra["weights"][:, None]).T @ Fs
            La = torch.linalg.cholesky(0.5 * (Ma + Ma.T))
            L_A[s] = -math.log(float(torch.cholesky_inverse(La).diagonal().sum().item())) - math.log(float(ra["efficiency_bound"]))

        def _epigraph_obj(z):
            return -(lam * z[8] + (1.0 - lam) * z[9])

        def _cons(z):
            xi = z[:8]
            tD, tA = z[8], z[9]
            out = []
            for s in range(3):
                M = (F_np.T * (v_np[s] * xi)) @ F_np
                sign, ld = np.linalg.slogdet(M)
                if sign <= 0:
                    return np.full(6, -1e6)
                out.append(ld / 3.0 - L_D[s] - tD)
                out.append(-np.log(np.trace(np.linalg.inv(M))) - L_A[s] - tA)
            return np.array(out)

        phi_ref = -float("inf")
        rng = np.random.default_rng(26400 + seed)
        for start in range(5):
            xi0 = np.ones(8) / 8.0 if start == 0 else rng.dirichlet(np.ones(8))
            z0 = np.concatenate([xi0, [-1.0, -1.0]])
            res_s = scipy_opt.minimize(
                _epigraph_obj, z0, method="SLSQP",
                bounds=[(1e-9, 1.0)] * 8 + [(-50.0, 50.0), (-50.0, 50.0)],
                constraints=[{"type": "eq", "fun": lambda z: np.sum(z[:8]) - 1.0}, {"type": "ineq", "fun": _cons}],
                options={"ftol": 1e-11, "maxiter": 500},
            )
            if res_s.success and np.min(_cons(res_s.x)) >= -1e-7:
                phi_ref = max(phi_ref, -float(res_s.fun))

        for iters in (5, 50, 2000):
            res = robust_compound_design(F, v, lam, references=None, tol=1e-12, max_iter=iters)
            assert res["gap"] >= phi_ref - res["value"] - 1e-9
