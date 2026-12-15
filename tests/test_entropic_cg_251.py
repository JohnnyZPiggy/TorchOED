"""Tests for §251 matrix-free CG adjoint of entropic_d_layer."""

import pytest
import torch

from torchoed import entropic_d_layer
from torchoed.solvers.differentiable import _entropic_cg_solve


def _gradient_from_adjoint(F, weights, inverse_rows, lam):
    moment = inverse_rows.mT @ (lam[:, None] * inverse_rows)
    return -2 * lam[:, None] * inverse_rows + 2 * weights[:, None] * (F @ moment)


@pytest.mark.parametrize("tau", [1.0, 0.1, 0.01])
def test_cg_matches_woodbury(tau):
    gen = torch.Generator().manual_seed(251)
    F_base = torch.randn(200, 5, generator=gen, dtype=torch.float64)
    upstream = torch.randn(200, generator=gen, dtype=torch.float64)
    adjoint_tol = 1e-9

    F_wb = F_base.clone().requires_grad_(True)
    (entropic_d_layer(F_wb, tau, adjoint="woodbury")["weights"] @ upstream).backward()

    F_cg = F_base.clone().requires_grad_(True)
    (entropic_d_layer(F_cg, tau, adjoint="cg", adjoint_tol=adjoint_tol)["weights"] @ upstream).backward()

    diff = float((F_cg.grad - F_wb.grad).norm())
    assert diff <= adjoint_tol


@pytest.mark.parametrize("k", [1, 3, 6])
def test_aposteriori_bounds_against_dense_oracle(k):
    gen = torch.Generator().manual_seed(251)
    F = torch.randn(200, 5, generator=gen, dtype=torch.float64)
    upstream = torch.randn(200, generator=gen, dtype=torch.float64)
    tau = 0.1

    out = entropic_d_layer(F, tau)
    w = out["weights"].detach()
    M = F.mT @ (w[:, None] * F)
    chol = torch.linalg.cholesky(M)
    whitened = torch.linalg.solve_triangular(chol, F.mT, upper=False).mT
    inverse_rows = torch.linalg.solve_triangular(chol.mT, whitened.mT, upper=True).mT

    # Independent dense oracle: G = tau diag(1/w) + (A A^T)^2
    K = whitened @ whitened.mT
    G = torch.diag(tau / w) + K.square()
    ones = torch.ones_like(upstream)
    sol = torch.linalg.solve(G, torch.stack((upstream, ones), dim=1))
    y_dense, s_dense = sol[:, 0], sol[:, 1]
    lam_dense = -(y_dense - s_dense * (y_dense.sum() / s_dense.sum()))
    grad_dense = _gradient_from_adjoint(F, w, inverse_rows, lam_dense)

    lam_cg, e_bound, e_grad_bound, iters = _entropic_cg_solve(
        F, w, whitened, inverse_rows, tau, upstream, tol=None, max_iter=k
    )
    assert iters == k
    grad_cg = _gradient_from_adjoint(F, w, inverse_rows, lam_cg)

    true_lam_err = float((lam_cg - lam_dense).norm())
    true_grad_err = float((grad_cg - grad_dense).norm())
    assert e_bound >= true_lam_err
    assert e_grad_bound >= true_grad_err


def test_gradcheck_cg_adjoint():
    gen = torch.Generator().manual_seed(2510)
    F = torch.randn(12, 3, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: entropic_d_layer(x, 0.1, adjoint="cg", adjoint_tol=1e-12)["weights"],
        (F,),
    )


def test_cg_validation():
    F = torch.randn(10, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="adjoint"):
        entropic_d_layer(F, 0.1, adjoint="invalid")
    with pytest.raises(ValueError, match="adjoint_tol"):
        entropic_d_layer(F, 0.1, adjoint="cg", adjoint_tol=0.0)
