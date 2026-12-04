import math

import pytest
import torch

from torchoed import choice_error, mnl_information

X_ORACLE = torch.tensor([[[1.0, 1.0], [-1.0, 1.0]], [[1.0, 1.0], [1.0, -1.0]]], dtype=torch.float64)


def test_section_167_oracles():
    b0 = torch.tensor([0.0, 0.0], dtype=torch.float64)
    torch.testing.assert_close(mnl_information(X_ORACLE, b0), torch.eye(2, dtype=torch.float64), atol=1e-15, rtol=0.0)
    assert math.isclose(choice_error(X_ORACLE, b0, "D"), 1.0, rel_tol=0.0, abs_tol=1e-15)
    b1 = torch.tensor([0.5, -0.5], dtype=torch.float64)
    torch.testing.assert_close(mnl_information(X_ORACLE, b1), 0.7864477329659274 * torch.eye(2, dtype=torch.float64), rtol=1e-14, atol=0.0)
    assert math.isclose(choice_error(X_ORACLE, b1, "D"), 1.2715403174076219, rel_tol=1e-14)
    assert math.isclose(choice_error(X_ORACLE, b1, "A"), 2.5430806348152437, rel_tol=1e-14)
    assert math.isclose(choice_error(X_ORACLE, torch.stack([b0, b1]), "D"), 1.135770158703811, rel_tol=1e-14)
    X_ex = X_ORACLE.clone()
    X_ex[0, 1] = torch.tensor([-1.0, -1.0], dtype=torch.float64)
    torch.testing.assert_close(mnl_information(X_ex, b0), torch.tensor([[1.0, 1.0], [1.0, 2.0]], dtype=torch.float64), atol=1e-15, rtol=0.0)


def test_explicit_formula_and_batch():
    g = torch.Generator().manual_seed(167)
    X = torch.randn(5, 3, 3, generator=g, dtype=torch.float64)
    beta = torch.randn(3, generator=g, dtype=torch.float64)
    M_ref = torch.zeros(3, 3, dtype=torch.float64)
    for s in range(X.shape[0]):
        p_s = torch.softmax(X[s] @ beta, dim=0)
        M_ref += X[s].T @ (torch.diag(p_s) - torch.outer(p_s, p_s)) @ X[s]
    torch.testing.assert_close(mnl_information(X, beta), M_ref, rtol=1e-12, atol=0.0)
    draws = torch.randn(4, 3, generator=g, dtype=torch.float64)
    stacked = torch.stack([mnl_information(X, draws[r]) for r in range(4)])
    torch.testing.assert_close(mnl_information(X, draws), stacked, rtol=1e-12, atol=0.0)


def test_gradient_matches_section_167():
    g = torch.Generator().manual_seed(167)
    X = torch.randn(5, 3, 3, generator=g, dtype=torch.float64).requires_grad_(True)
    beta = torch.randn(3, generator=g, dtype=torch.float64)
    M = mnl_information(X, beta)
    (grad,) = torch.autograd.grad(torch.logdet(M), X)
    X_d, G = X.detach(), torch.linalg.inv(M.detach())
    P = torch.softmax(X_d @ beta, dim=-1)
    Z = X_d - (P.unsqueeze(-1) * X_d).sum(dim=1, keepdim=True)
    h = torch.einsum("sjp,pq,sjq->sj", Z, G, Z)
    grad_ref = P.unsqueeze(-1) * (2.0 * (Z @ G) + (h - (P * h).sum(dim=1, keepdim=True)).unsqueeze(-1) * beta)
    torch.testing.assert_close(grad, grad_ref, rtol=1e-10, atol=0.0)


def test_singular_and_invalid_arguments():
    b = torch.zeros(2, dtype=torch.float64)
    assert math.isinf(choice_error(torch.ones(2, 2, 2, dtype=torch.float64), b, "D"))
    assert math.isinf(choice_error(torch.ones(2, 2, 2, dtype=torch.float64), b, "A"))
    for args in [(X_ORACLE.float(), b), (X_ORACLE[:, :1, :], b), (X_ORACLE, torch.zeros(3, dtype=torch.float64))]:
        with pytest.raises(ValueError):
            mnl_information(*args)
    with pytest.raises(ValueError):
        choice_error(X_ORACLE, b, "I")
