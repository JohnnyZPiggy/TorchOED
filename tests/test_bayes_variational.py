"""Tests for variational posterior and marginal EIG bounds (P7 gate §179)."""
import math
import torch
from torch.distributions import MultivariateNormal
from torchoed import linear_gaussian_eig, marginal_eig_bound, posterior_eig_bound


def _lg_ll(X: torch.Tensor, sigma: float):
    c = -0.5 * X.shape[0] * math.log(2.0 * math.pi * sigma**2)
    return lambda y, th: c - 0.5 * ((y[:, None, :] - th @ X.T) ** 2).sum(-1) / (sigma**2)


def test_variational_eig_oracle_s179():
    g = torch.Generator().manual_seed(0)
    X = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
    eye = torch.eye(2, dtype=torch.float64)
    assert abs(linear_gaussian_eig(X, eye, 1.0).item() - math.log(3.0)) <= 1e-12
    N = 200_000
    theta = torch.randn((N, 2), generator=g, dtype=torch.float64)
    y = theta @ X.T + torch.randn((N, 2), generator=g, dtype=torch.float64)
    K = X.T / 3.0
    prior = MultivariateNormal(torch.zeros(2, dtype=torch.float64), eye)
    ll = _lg_ll(X, 1.0)
    for S, target in [(eye, 2.0 / 3.0), (eye / 3.0, math.log(3.0))]:
        r = posterior_eig_bound(lambda th, yy, S=S: MultivariateNormal(yy @ K.T, S).log_prob(th), prior.log_prob, theta, y)
        assert abs(r["eig"].item() - target) <= 4.0 * r["se"].item()
    for V, target in [(2.0 * eye, 0.5 + math.log(2.0)), (3.0 * eye, math.log(3.0))]:
        r = marginal_eig_bound(ll, MultivariateNormal(torch.zeros(2, dtype=torch.float64), V).log_prob, theta, y)
        assert abs(r["eig"].item() - target) <= 4.0 * r["se"].item()


def test_variational_eig_closed_forms_s179():
    g = torch.Generator().manual_seed(0)
    N = 100_000
    for d, n in [(1, 1), (2, 1), (1, 3), (2, 3), (3, 2)]:
        def spd(k):
            B = torch.randn((k, k), generator=g, dtype=torch.float64)
            return B @ B.T + 0.5 * torch.eye(k, dtype=torch.float64)

        Sigma, S, V = spd(d), spd(d), spd(n)
        X, mu = torch.randn((n, d), generator=g, dtype=torch.float64), torch.randn(d, generator=g, dtype=torch.float64)
        A, b, m = torch.randn((d, n), generator=g, dtype=torch.float64), torch.randn(d, generator=g, dtype=torch.float64), torch.randn(n, generator=g, dtype=torch.float64)
        sig2 = 0.5 + 1.5 * torch.rand((), generator=g, dtype=torch.float64).item()
        sigma = math.sqrt(sig2)
        theta = mu + torch.randn((N, d), generator=g, dtype=torch.float64) @ torch.linalg.cholesky(Sigma).T
        y = theta @ X.T + sigma * torch.randn((N, n), generator=g, dtype=torch.float64)
        C, m0 = X @ Sigma @ X.T + sig2 * torch.eye(n, dtype=torch.float64), X @ mu
        K = Sigma @ X.T @ torch.linalg.inv(C)
        P, r_vec = Sigma - K @ X @ Sigma, mu - A @ m0 - b
        T = P + (A - K) @ C @ (A - K).T + torch.outer(r_vec, r_vec)
        L_closed = 0.5 * (torch.linalg.slogdet(Sigma).logabsdet - torch.linalg.slogdet(S).logabsdet + d - torch.linalg.solve(S, T).trace()).item()
        W = C + torch.outer(m - m0, m - m0)
        U_closed = 0.5 * (torch.linalg.slogdet(V).logabsdet - n * math.log(sig2) - n + torch.linalg.solve(V, W).trace()).item()
        exact = linear_gaussian_eig(X, Sigma, sigma).item()
        assert L_closed <= exact + 1e-12 and exact <= U_closed + 1e-12
        rp = posterior_eig_bound(lambda th, yy: MultivariateNormal(yy @ A.T + b, S).log_prob(th), MultivariateNormal(mu, Sigma).log_prob, theta, y)
        rm = marginal_eig_bound(_lg_ll(X, sigma), MultivariateNormal(m, V).log_prob, theta, y)
        assert abs(rp["eig"].item() - L_closed) <= 4.0 * rp["se"].item()
        assert abs(rm["eig"].item() - U_closed) <= 4.0 * rm["se"].item()
