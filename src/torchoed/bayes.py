"""Bayesian experimental design utilities."""
from collections.abc import Callable
import torch

from .solvers.gradient import gradient_design as gradient_design


def linear_gaussian_eig(
    X: torch.Tensor, prior_covariance: torch.Tensor, noise_sd: float = 1.0
) -> torch.Tensor:
    """Expected information gain of y = X θ + ε, θ ~ N(μ, Σ), ε ~ N(0, noise_sd² I), in nats."""
    L = torch.linalg.cholesky(prior_covariance.to(dtype=X.dtype, device=X.device))
    XL = X @ L
    eye = torch.eye(X.shape[-1], dtype=X.dtype, device=X.device)
    return torch.linalg.slogdet(eye + (XL.mT @ XL) / (noise_sd**2)).logabsdet / 2


def greedy_eig_design(
    F: torch.Tensor, prior_covariance: torch.Tensor, n: int, noise_sd: float = 1.0
) -> dict[str, torch.Tensor]:
    """Greedy sequential selection of n candidate rows of F maximizing linear-Gaussian EIG."""
    S = prior_covariance.to(dtype=F.dtype, device=F.device).clone()
    var = noise_sd**2
    ids = torch.empty(n, dtype=torch.long, device=F.device)
    gains = torch.empty(n, dtype=F.dtype, device=F.device)
    for t in range(n):
        FS = F @ S
        q = (FS * F).sum(dim=-1)
        idx = torch.argmax(q)
        qt = q[idx]
        ids[t] = idx
        gains[t] = 0.5 * torch.log1p(qt / var)
        sf = FS[idx]
        S = S - torch.outer(sf, sf) / (var + qt)
        S = 0.5 * (S + S.mT)
    return {"ids": ids, "gains": gains, "eig": gains.sum()}


_LL = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def nmc_eig(
    log_likelihood: _LL, theta: torch.Tensor, y: torch.Tensor, theta_inner: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Nested Monte Carlo EIG estimator in nats (Ryan 2003; Rainforth et al. 2018).

    For finite M the expectation is >= true EIG (upward bias decreasing in M);
    `se` is the outer-sample Monte Carlo standard error only.
    """
    N, p = theta.shape
    M = theta_inner.shape[-2]
    outer = log_likelihood(y, theta[:, None, :])[:, 0]
    inner = log_likelihood(y, theta_inner.expand(N, M, p))
    terms = outer - (torch.logsumexp(inner, dim=1) - inner.new_tensor(M).log())
    return {"eig": terms.mean(), "se": terms.std() / (N**0.5)}


def pce_eig(
    log_likelihood: _LL, theta: torch.Tensor, y: torch.Tensor, theta_contrast: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Prior contrastive EIG lower bound in nats (Foster et al. 2019, 2020).

    The expectation is <= true EIG (downward bias decreasing in L) and every
    term is <= log(L + 1); `se` is the outer-sample MC standard error only.
    """
    N, p = theta.shape
    L = theta_contrast.shape[-2]
    outer = log_likelihood(y, theta[:, None, :])[:, 0]
    inner = log_likelihood(y, theta_contrast.expand(N, L, p))
    terms = outer - (torch.logsumexp(torch.cat([outer[:, None], inner], dim=1), dim=1) - inner.new_tensor(L + 1).log())
    return {"eig": terms.mean(), "se": terms.std() / (N**0.5)}


def posterior_eig_bound(
    log_q: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    log_prior: Callable[[torch.Tensor], torch.Tensor],
    theta: torch.Tensor, y: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Variational posterior EIG lower bound in nats (§179): E[eig] <= EIG for fixed q.

    Same-sample fitting of q can reverse the bias (§179); `se` is the MC SE of the bound, not EIG.
    """
    terms = log_q(theta, y) - log_prior(theta)
    return {"eig": terms.mean(), "se": terms.std() / (theta.shape[0] ** 0.5)}


def marginal_eig_bound(
    log_likelihood: _LL,
    log_q: Callable[[torch.Tensor], torch.Tensor],
    theta: torch.Tensor, y: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Variational marginal EIG upper bound in nats (§179): E[eig] >= EIG for fixed q.

    Same-sample fitting of q can reverse the bias (§179); `se` is the MC SE of the bound, not EIG.
    """
    terms = log_likelihood(y, theta[:, None, :])[:, 0] - log_q(y)
    return {"eig": terms.mean(), "se": terms.std() / (theta.shape[0] ** 0.5)}


def _validate_critic_batches(theta: torch.Tensor, y: torch.Tensor, min_k: int) -> tuple[int, int]:
    if theta.ndim != 3 or y.ndim != 3 or theta.shape[:2] != y.shape[:2]:
        raise ValueError("theta and y must be 3-D tensors with matching (n, K) batch shapes")
    n, K = theta.shape[0], theta.shape[1]
    if n < 2 or K < min_k:
        raise ValueError(f"require n >= 2 and K >= {min_k}")
    return n, K


def _infonce_batch_terms(scores: torch.Tensor) -> torch.Tensor:
    K = scores.shape[1]
    diag = torch.diagonal(scores, dim1=1, dim2=2)
    return (diag - torch.logsumexp(scores, dim=1) + scores.new_tensor(K).log()).mean(dim=1)


def infonce_eig_bound(
    critic: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    theta: torch.Tensor, y: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """InfoNCE critic EIG lower bound in nats (P7 gate §201): E[eig] <= min(EIG, log K).

    Evaluates `critic(theta[:, :, None, :], y[:, None, :, :])` -> `(n, K, K)` with `T[b, j, k] = T(theta_{b,j}, y_{b,k})`.
    Valid for a critic fixed independently of evaluation batches (use holdout batches); reports batch-level SE.
    """
    n, _ = _validate_critic_batches(theta, y, 1)
    z = _infonce_batch_terms(critic(theta[:, :, None, :], y[:, None, :, :]))
    return {"eig": z.mean(), "se": z.std(correction=1) / (n ** 0.5)}


def nwj_eig_bound(
    critic: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    theta: torch.Tensor, y: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """NWJ (f-divergence) critic EIG lower bound in nats (P7 gate §201): E[eig] <= EIG (K >= 2).

    Evaluates `critic(theta[:, :, None, :], y[:, None, :, :])` -> `(n, K, K)` with `T[b, j, k] = T(theta_{b,j}, y_{b,k})`.
    Valid for an independent critic (use holdout batches); may be heavy-tailed for poor critics; batch-level SE.
    """
    n, K = _validate_critic_batches(theta, y, 2)
    scores = critic(theta[:, :, None, :], y[:, None, :, :])
    diag = torch.diagonal(scores, dim1=1, dim2=2).mean(dim=1)
    mask = ~torch.eye(K, dtype=torch.bool, device=scores.device)
    w = diag - torch.exp(scores[:, mask] - 1.0).mean(dim=1)
    return {"eig": w.mean(), "se": w.std(correction=1) / (n ** 0.5)}


def _spce_snmc_terms(log_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    L = log_p.shape[1] - 1
    a0 = log_p[:, 0]
    z_pce = a0 - torch.logsumexp(log_p, dim=1) + log_p.new_tensor(L + 1).log()
    z_nmc = a0 - torch.logsumexp(log_p[:, 1:], dim=1) + log_p.new_tensor(L).log()
    return z_pce, z_nmc


def _policy_rollout_terms(
    policy: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    simulate: Callable[[torch.Tensor, torch.Tensor, torch.Generator | None], torch.Tensor],
    log_likelihood: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    prior_sample: Callable[[int, torch.Generator | None], torch.Tensor],
    T: int, L: int, n: int, generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    theta0 = prior_sample(n, generator)
    contrasts = prior_sample(n * L, generator).reshape(n, L, -1)
    theta_all = torch.cat([theta0[:, None, :], contrasts], dim=1)
    xi_hist = theta0.new_empty((n, 0, 0))
    y_hist = theta0.new_empty((n, 0, 0))
    log_p = theta0.new_zeros((n, L + 1))
    for t in range(T):
        xi = policy(xi_hist, y_hist)
        y = simulate(theta0, xi, generator)
        log_p = log_p + log_likelihood(y, theta_all, xi)
        xi_hist = xi[:, None, :] if t == 0 else torch.cat([xi_hist, xi[:, None, :]], dim=1)
        y_hist = y[:, None, :] if t == 0 else torch.cat([y_hist, y[:, None, :]], dim=1)
    return _spce_snmc_terms(log_p)


def policy_eig_bounds(
    policy: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    simulate: Callable[[torch.Tensor, torch.Tensor, torch.Generator | None], torch.Tensor],
    log_likelihood: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    prior_sample: Callable[[int, torch.Generator | None], torch.Tensor],
    *, T: int, L: int, n: int, generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Sequential PCE/NMC bounds on total policy EIG in nats (P7 gate §196).

    Satisfies E[spce] <= I_T(pi) <= E[snmc] in expectation (not for a realized sample);
    standard errors assume independent contrast draws per outer trajectory.
    """
    if type(T) is not int or T < 1 or type(L) is not int or L < 1 or type(n) is not int or n < 2:
        raise ValueError("require int T >= 1, L >= 1, and n >= 2")
    z_pce, z_nmc = _policy_rollout_terms(policy, simulate, log_likelihood, prior_sample, T, L, n, generator)
    scale = n ** 0.5
    return {
        "spce": float(z_pce.mean()), "spce_se": float(z_pce.std(correction=1) / scale),
        "snmc": float(z_nmc.mean()), "snmc_se": float(z_nmc.std(correction=1) / scale),
    }
