"""Pathwise sPCE policy training for sequential Bayesian experimental design (§199 (a))."""
from collections.abc import Callable
import torch

from ..bayes import _policy_rollout_terms, infonce_eig_bound, policy_eig_bounds


def spce_policy_design(
    policy: torch.nn.Module,
    simulate: Callable[[torch.Tensor, torch.Tensor, torch.Generator | None], torch.Tensor],
    log_likelihood: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    prior_sample: Callable[[int, torch.Generator | None], torch.Tensor],
    *, T: int, L: int, n: int, steps: int, lr: float = 0.01,
    n_eval: int | None = None, generator: torch.Generator | None = None,
    betas: tuple[float, float] = (0.9, 0.999), lr_gamma: float = 1.0, lr_decay_every: int = 1000,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float | int | torch.Tensor]:
    """Train a sequential design policy by pathwise sPCE gradients (P7 gate §199 (a)).

    Training values in ``history`` are biased-low sPCE bounds (§196), not I_T; final
    bounds use fresh float64 Monte Carlo draws with SE from independent contrasts (§199 (d)).
    Foster et al. (2021, App. C.1) DAD settings: ``betas=(0.8, 0.998)``, ``lr_gamma=0.98``, ``lr_decay_every=1000``.
    Pass the same ``optimizer`` to consecutive calls to continue training without resetting Adam's moments.
    """
    if type(T) is not int or T < 1 or type(L) is not int or L < 1 or type(n) is not int or n < 2:
        raise ValueError("require int T >= 1, L >= 1, and n >= 2")
    if (type(steps) is not int or steps < 1
            or (optimizer is None and (isinstance(lr, bool) or not isinstance(lr, (int, float))
                                       or lr != lr or abs(lr) == float("inf") or lr <= 0.0))
            or (n_eval is not None and (type(n_eval) is not int or n_eval < 2))):
        raise ValueError("require int steps >= 1, finite lr > 0, and int n_eval >= 2")
    opt = torch.optim.Adam(policy.parameters(), lr=float(lr), betas=betas) if optimizer is None else optimizer
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=lr_decay_every, gamma=lr_gamma)
    history = torch.empty(steps, dtype=torch.float64)
    for step in range(steps):
        opt.zero_grad()
        z_pce, _ = _policy_rollout_terms(policy, simulate, log_likelihood, prior_sample, T, L, n, generator)
        mean_z = z_pce.mean()
        (-mean_z).backward()
        opt.step()
        sched.step()
        history[step] = float(mean_z.detach())
    with torch.no_grad():
        ev = policy_eig_bounds(
            policy, simulate, log_likelihood, prior_sample,
            T=T, L=L, n=n if n_eval is None else n_eval, generator=generator,
        )
    return {
        "spce": ev["spce"], "spce_se": ev["spce_se"],
        "snmc": ev["snmc"], "snmc_se": ev["snmc_se"],
        "history": history, "steps": steps,
    }


def _policy_histories(
    policy: torch.nn.Module,
    simulate: Callable[[torch.Tensor, torch.Tensor, torch.Generator | None], torch.Tensor],
    prior_sample: Callable[[int, torch.Generator | None], torch.Tensor],
    T: int, N: int, generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    theta = prior_sample(N, generator)
    xi_hist, y_hist = theta.new_empty((N, 0, 0)), theta.new_empty((N, 0, 0))
    parts: list[torch.Tensor] = []
    for t in range(T):
        xi = policy(xi_hist, y_hist)
        y = simulate(theta, xi, generator)
        parts.extend((xi, y))
        xi_hist = xi[:, None, :] if t == 0 else torch.cat((xi_hist, xi[:, None, :]), dim=1)
        y_hist = y[:, None, :] if t == 0 else torch.cat((y_hist, y[:, None, :]), dim=1)
    return theta, torch.cat(parts, dim=1)


def infonce_policy_design(
    policy: torch.nn.Module, critic: torch.nn.Module,
    simulate: Callable[[torch.Tensor, torch.Tensor, torch.Generator | None], torch.Tensor],
    prior_sample: Callable[[int, torch.Generator | None], torch.Tensor],
    *, T: int, K: int, n: int, steps: int, lr: float = 0.01,
    n_eval: int | None = None, generator: torch.Generator | None = None,
) -> dict[str, float | int | torch.Tensor]:
    """Jointly train a sequential design policy and InfoNCE critic for implicit models (P7 gate §208).

    Training values in ``history`` are optimistic/biased and not bounds; final ``infonce`` uses fresh
    float64 batches with frozen parameters and satisfies E[infonce] <= min(I_T, log K) (§208 (c)).
    """
    if (type(T) is not int or T < 1 or type(K) is not int or K < 2 or type(n) is not int or n < 2
            or type(steps) is not int or steps < 0 or isinstance(lr, bool)
            or not isinstance(lr, (int, float)) or lr != lr or abs(lr) == float("inf") or lr <= 0.0
            or (n_eval is not None and (type(n_eval) is not int or n_eval < 2))):
        raise ValueError("require int T >= 1, K >= 2, n >= 2, steps >= 0, finite lr > 0, and int n_eval >= 2")
    history = torch.empty(steps, dtype=torch.float64)
    if steps > 0:
        params = list(policy.parameters()) + list(critic.parameters())
        opt = torch.optim.Adam(params, lr=float(lr)) if params else None
        for step in range(steps):
            if opt is not None:
                opt.zero_grad()
            theta, h = _policy_histories(policy, simulate, prior_sample, T, n * K, generator)
            obj = infonce_eig_bound(critic, theta.reshape(n, K, -1), h.reshape(n, K, -1))["eig"]
            if opt is not None:
                (-obj).backward()
                opt.step()
            history[step] = float(obj.detach())
    ne = n if n_eval is None else n_eval
    with torch.no_grad():
        theta, h = _policy_histories(policy, simulate, prior_sample, T, ne * K, generator)
        ev = infonce_eig_bound(critic, theta.reshape(ne, K, -1), h.reshape(ne, K, -1))
    return {"infonce": float(ev["eig"]), "infonce_se": float(ev["se"]), "history": history, "steps": steps}
