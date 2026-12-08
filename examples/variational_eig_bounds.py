"""Variational posterior and marginal EIG bounds on the §179 linear-Gaussian oracle."""
import math
import torch
from torch.distributions import MultivariateNormal
from torchoed import (
    linear_gaussian_eig, marginal_eig_bound, nmc_eig, pce_eig, posterior_eig_bound,
)

X = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)


def main(n: int = 100_000, inner: int = 100) -> list[dict[str, object]]:
    eye = torch.eye(2, dtype=torch.float64)
    zero = torch.zeros(2, dtype=torch.float64)
    A = X.T / 3.0
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(n, 2, generator=g, dtype=torch.float64)
    y = theta @ X.T + torch.randn(n, 2, generator=g, dtype=torch.float64)
    theta_inner = torch.randn(n, inner, 2, generator=g, dtype=torch.float64)
    prior = MultivariateNormal(zero, eye)

    def log_lik(y_obs: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
        return MultivariateNormal(th @ X.T, eye).log_prob(y_obs[:, None, :])

    exact = float(linear_gaussian_eig(X, eye))
    specs = [
        ("nmc_eig", f"inner L={inner}", nmc_eig(log_lik, theta, y, theta_inner), None, "upward-biased"),
        ("pce_eig", f"inner L={inner}", pce_eig(log_lik, theta, y, theta_inner), None, "lower"),
        ("posterior_eig_bound", "N(Ay, I)", posterior_eig_bound(
            lambda th, yo: MultivariateNormal(yo @ A.T, eye).log_prob(th), prior.log_prob, theta, y), 2.0 / 3.0, "lower"),
        ("posterior_eig_bound", "N(Ay, I/3)", posterior_eig_bound(
            lambda th, yo: MultivariateNormal(yo @ A.T, eye / 3.0).log_prob(th), prior.log_prob, theta, y), math.log(3.0), "lower"),
        ("marginal_eig_bound", "N(0, 2I)", marginal_eig_bound(
            log_lik, MultivariateNormal(zero, 2.0 * eye).log_prob, theta, y), 0.5 + math.log(2.0), "upper"),
        ("marginal_eig_bound", "N(0, 3I)", marginal_eig_bound(
            log_lik, MultivariateNormal(zero, 3.0 * eye).log_prob, theta, y), math.log(3.0), "upper"),
    ]
    rows: list[dict[str, object]] = []
    print(f"linear_gaussian_eig = {exact:.12f} (log 3 = {math.log(3.0):.12f}), N = {n}, L = {inner}")
    print(f"{'estimator':<20} {'q':<12} {'estimate':>10} {'MC SE':>10} {'target':>10}  bias")
    for name, q_label, res, target, bias in specs:
        est, se = float(res["eig"]), float(res["se"])
        rows.append(dict(estimator=name, q=q_label, estimate=est, se=se, target=target, bias=bias, exact=exact))
        t_str = "—" if target is None else f"{target:.6f}"
        print(f"{name:<20} {q_label:<12} {est:>10.6f} {se:>10.6f} {t_str:>10}  {bias}")
    return rows


if __name__ == "__main__":
    main()
