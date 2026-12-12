import math
import pytest
import torch

from torchoed.bayes import _policy_rollout_terms
from torchoed.solvers.policy import spce_policy_design


def _prior(m: int, gen: torch.Generator | None) -> torch.Tensor:
    return torch.randn((m, 1), generator=gen, dtype=torch.float64)


def _sim(theta: torch.Tensor, xi: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
    return xi * theta + torch.randn(theta.shape, generator=gen, dtype=torch.float64)


def _loglik(y: torch.Tensor, theta: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    diff = y[:, None, :] - xi[:, None, :] * theta
    return -0.5 * (diff.square().sum(dim=-1) + math.log(2.0 * math.pi))


class _AdaptiveTwoStep(torch.nn.Module):
    def __init__(self, phi: list[float]):
        super().__init__()
        self.phi = torch.nn.Parameter(torch.tensor(phi, dtype=torch.float64))

    def forward(self, xi_hist: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        if xi_hist.shape[1] == 0:
            return torch.ones((xi_hist.shape[0], 1), dtype=torch.float64)
        return torch.tanh(self.phi[0] + self.phi[1] * y_hist[:, 0, :])


class _NonAdaptive(torch.nn.Module):
    def __init__(self, T: int):
        super().__init__()
        self.phi = torch.nn.Parameter(torch.full((T,), 0.1, dtype=torch.float64))

    def forward(self, xi_hist: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        t = xi_hist.shape[1]
        return torch.tanh(self.phi[t]).expand(xi_hist.shape[0], 1)


def test_pathwise_gradient_oracle():
    pol = _AdaptiveTwoStep([0.3, 0.7])
    z, _ = _policy_rollout_terms(pol, _sim, _loglik, _prior, 2, 10, 20_000, torch.Generator().manual_seed(199))
    (g_auto,) = torch.autograd.grad(z.mean(), pol.phi)
    h = 1e-5
    g_fd = torch.empty(2, dtype=torch.float64)
    with torch.no_grad():
        for j in range(2):
            vals = []
            for sgn in (1.0, -1.0):
                p2 = _AdaptiveTwoStep([0.3 + (sgn * h if j == 0 else 0.0), 0.7 + (sgn * h if j == 1 else 0.0)])
                z2, _ = _policy_rollout_terms(p2, _sim, _loglik, _prior, 2, 10, 20_000, torch.Generator().manual_seed(199))
                vals.append(float(z2.mean()))
            g_fd[j] = (vals[0] - vals[1]) / (2.0 * h)
    assert torch.allclose(g_auto, g_fd, rtol=1e-6, atol=0.0)

    grads = []
    for s in range(20):
        pol_s = _AdaptiveTwoStep([0.3, 0.7])
        zs, _ = _policy_rollout_terms(pol_s, _sim, _loglik, _prior, 2, 10, 20_000, torch.Generator().manual_seed(1000 + s))
        grads.append(torch.autograd.grad(zs.mean(), pol_s.phi)[0])
    gs = torch.stack(grads)
    mean_g, se_g = gs.mean(dim=0), gs.std(dim=0, correction=1) / math.sqrt(20.0)
    oracle = torch.tensor([0.0231388, 0.0801753], dtype=torch.float64)
    oracle_se = torch.tensor([0.00139, 0.00097], dtype=torch.float64)
    comb_se = (se_g.square() + oracle_se.square()).sqrt()
    assert bool(((mean_g - oracle).abs() <= 4.0 * comb_se).all())


def test_training_reaches_oracle_and_validation():
    pol = _NonAdaptive(2)
    res = spce_policy_design(
        pol, _sim, _loglik, _prior,
        T=2, L=10, n=2000, steps=300, lr=0.05, n_eval=50_000,
        generator=torch.Generator().manual_seed(2026),
    )
    assert res["spce"] - 4.0 * res["spce_se"] <= 0.48148025
    assert res["spce"] + 4.0 * res["spce_se"] >= 0.47
    assert float(res["history"][-1]) > float(res["history"][0])
    with pytest.raises(ValueError):
        spce_policy_design(pol, _sim, _loglik, _prior, T=2, L=10, n=100, steps=0)


def test_spce_policy_betas_and_step_lr_oracle():
    betas, lr, lr_gamma, lr_decay_every, steps = (0.8, 0.998), 0.05, 0.5, 10, 30
    pol = _NonAdaptive(2)
    res = spce_policy_design(
        pol, _sim, _loglik, _prior, T=2, L=8, n=64, steps=steps, lr=lr,
        generator=torch.Generator().manual_seed(1590),
        betas=betas, lr_gamma=lr_gamma, lr_decay_every=lr_decay_every,
    )
    pol_ref = _NonAdaptive(2)
    opt = torch.optim.Adam(pol_ref.parameters(), lr=lr, betas=betas)
    gen_ref = torch.Generator().manual_seed(1590)
    hist_ref = torch.empty(steps, dtype=torch.float64)
    for k in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr * (lr_gamma ** (k // lr_decay_every))
        opt.zero_grad()
        z, _ = _policy_rollout_terms(pol_ref, _sim, _loglik, _prior, 2, 8, 64, gen_ref)
        m = z.mean()
        (-m).backward()
        opt.step()
        hist_ref[k] = float(m.detach())
    assert torch.allclose(res["history"], hist_ref, atol=1e-12, rtol=0.0)

    r_def = spce_policy_design(
        _NonAdaptive(2), _sim, _loglik, _prior, T=2, L=8, n=64, steps=15, lr=0.05,
        generator=torch.Generator().manual_seed(1591),
    )
    r_exp = spce_policy_design(
        _NonAdaptive(2), _sim, _loglik, _prior, T=2, L=8, n=64, steps=15, lr=0.05,
        generator=torch.Generator().manual_seed(1591),
        betas=(0.9, 0.999), lr_gamma=1.0, lr_decay_every=1000,
    )
    assert torch.equal(r_def["history"], r_exp["history"])


def test_spce_shared_adam_schedule_and_state():
    policy = _NonAdaptive(2)
    opt = torch.optim.Adam(policy.parameters(), lr=0.01)
    for stage in range(2):
        spce_policy_design(policy, _sim, _loglik, _prior, T=2, L=3, n=8, steps=4,
                           optimizer=opt, lr_gamma=0.5, lr_decay_every=2,
                           generator=torch.Generator().manual_seed(stage))
        assert opt.param_groups[0]["lr"] == pytest.approx(0.01 * 0.5**(2*(stage + 1)), abs=1e-15, rel=0)
    assert all(opt.state[p]["step"].item() == 8 for p in policy.parameters())


def test_spce_shared_adam_matches_continuous_training():
    whole, split = _NonAdaptive(2), _NonAdaptive(2)
    opts = dict(T=2, L=3, n=8, lr=0.01, lr_gamma=0.5, lr_decay_every=2)
    seed = 1655
    spce_policy_design(whole, _sim, _loglik, _prior, steps=8,
                       generator=torch.Generator().manual_seed(seed), **opts)
    opt = torch.optim.Adam(split.parameters(), lr=0.01)
    continuation = torch.Generator().manual_seed(seed)
    # Match the training draw position without advancing through the final evaluation.
    with torch.no_grad():
        for _ in range(4):
            _policy_rollout_terms(split, _sim, _loglik, _prior, 2, 3, 8, continuation)
    spce_policy_design(split, _sim, _loglik, _prior, steps=4, optimizer=opt,
                       generator=torch.Generator().manual_seed(seed), **opts)
    spce_policy_design(split, _sim, _loglik, _prior, steps=4, optimizer=opt,
                       generator=continuation, **opts)
    assert all(torch.equal(a, b) for a, b in zip(whole.parameters(), split.parameters()))
