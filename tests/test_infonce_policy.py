"""Tests for §208 infonce_policy_design joint policy/critic training (#1446)."""

import math
import pytest
import torch

from torchoed.bayes import infonce_eig_bound, policy_eig_bounds
from torchoed.solvers.policy import _policy_histories, infonce_policy_design


def _prior(n: int, gen: torch.Generator | None) -> torch.Tensor:
    return torch.randn((n, 1), generator=gen, dtype=torch.float64)


def _sim(theta: torch.Tensor, xi: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
    return xi * theta + torch.randn(theta.shape, generator=gen, dtype=torch.float64)


def _loglik(y: torch.Tensor, theta: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    diff = y[:, None, :] - xi[:, None, :] * theta
    return -0.5 * (diff.square().sum(dim=-1) + math.log(2.0 * math.pi))


class _ConstPolicy(torch.nn.Module):
    def forward(self, xi_hist: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        return torch.ones((xi_hist.shape[0], 1), dtype=torch.float64)


class _TanhPolicy(torch.nn.Module):
    def __init__(self, phi: tuple[float, float] = (0.05, 0.05), c: float = 0.0):
        super().__init__()
        self.phi = torch.nn.Parameter(torch.tensor(phi, dtype=torch.float64))
        self.c = torch.nn.Parameter(torch.tensor(c, dtype=torch.float64))

    def forward(self, xi_hist: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        t = xi_hist.shape[1]
        y_prev = torch.zeros((xi_hist.shape[0], 1), dtype=torch.float64) if t == 0 else y_hist[:, -1, :]
        return torch.tanh(self.phi[t] + self.c * y_prev)


class _OptCritic(torch.nn.Module):
    def forward(self, theta: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        z = h[..., 1] + h[..., 3]
        th = theta[..., 0]
        return 0.5 * math.log(3.0) - 0.25 * (z - 2.0 * th).square() + (z.square() / 12.0)


class _LogLikCritic(torch.nn.Module):
    def forward(self, theta: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        th = theta[..., 0]
        return -0.5 * ((h[..., 1] - th).square() + (h[..., 3] - th).square() + 2.0 * math.log(2.0 * math.pi))


class _MLPCritic(torch.nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(5, 24, dtype=torch.float64), torch.nn.Tanh(),
            torch.nn.Linear(24, 24, dtype=torch.float64), torch.nn.Tanh(),
            torch.nn.Linear(24, 1, dtype=torch.float64),
        )

    def forward(self, theta: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        n, K = theta.shape[0], theta.shape[1]
        tb = theta.expand(n, K, h.shape[2], theta.shape[-1])
        hb = h.expand(n, K, h.shape[2], h.shape[-1])
        return self.net(torch.cat((tb, hb), dim=-1)).squeeze(-1)


def test_section_208_oracle_and_spce_crosscheck():
    pol = _ConstPolicy()
    r2 = infonce_policy_design(pol, _OptCritic(), _sim, _prior, T=2, K=2, n=2, steps=0,
                               n_eval=200_000, generator=torch.Generator().manual_seed(2081))
    assert abs(r2["infonce"] - 0.238734) <= 4.0 * r2["infonce_se"]
    r16 = infonce_policy_design(pol, _OptCritic(), _sim, _prior, T=2, K=16, n=2, steps=0,
                                n_eval=20_000, generator=torch.Generator().manual_seed(2082))
    assert abs(r16["infonce"] - 0.5013) <= 4.0 * r16["infonce_se"] + 1e-4
    r8 = infonce_policy_design(pol, _LogLikCritic(), _sim, _prior, T=2, K=8, n=2, steps=0,
                               n_eval=20_000, generator=torch.Generator().manual_seed(2083))
    sp = policy_eig_bounds(pol, _sim, _loglik, _prior, T=2, L=7, n=20_000,
                           generator=torch.Generator().manual_seed(2084))
    assert abs(r8["infonce"] - sp["spce"]) <= 4.0 * math.hypot(r8["infonce_se"], sp["spce_se"])


def test_gradient_matches_crn_finite_differences():
    pol = _TanhPolicy((0.3, -0.4), 0.25)
    critic = _MLPCritic(seed=1446)

    def eval_obj() -> torch.Tensor:
        th, h = _policy_histories(pol, _sim, _prior, 2, 64 * 4, torch.Generator().manual_seed(99))
        return infonce_eig_bound(critic, th.reshape(64, 4, -1), h.reshape(64, 4, -1))["eig"]

    obj = eval_obj()
    grads = torch.autograd.grad(obj, list(pol.parameters()))
    eps = 1e-6
    for p, g in zip(pol.parameters(), grads):
        fd = torch.empty_like(p)
        with torch.no_grad():
            for idx in range(p.numel()):
                flat = p.view(-1)
                orig = float(flat[idx])
                flat[idx] = orig + eps
                fp = float(eval_obj())
                flat[idx] = orig - eps
                fm = float(eval_obj())
                flat[idx] = orig
                fd.view(-1)[idx] = (fp - fm) / (2.0 * eps)
        assert torch.allclose(g, fd, rtol=1e-5, atol=1e-7)


def test_training_improves_and_validation():
    pol = _TanhPolicy((0.05, -0.05), 0.02)
    critic = _MLPCritic(seed=2080)
    r0 = infonce_policy_design(pol, critic, _sim, _prior, T=2, K=16, n=64, steps=0,
                               n_eval=500, generator=torch.Generator().manual_seed(55))
    rt = infonce_policy_design(pol, critic, _sim, _prior, T=2, K=16, n=64, steps=300, lr=0.01,
                               n_eval=500, generator=torch.Generator().manual_seed(56))
    assert rt["infonce"] > r0["infonce"] + 0.1
    assert rt["infonce"] <= 0.5 * math.log(3.0) + 4.0 * rt["infonce_se"]
    with pytest.raises(ValueError):
        infonce_policy_design(pol, critic, _sim, _prior, T=2, K=1, n=4, steps=0)
    with pytest.raises(ValueError):
        infonce_policy_design(pol, critic, _sim, _prior, T=2, K=2, n=4, steps=-1)
