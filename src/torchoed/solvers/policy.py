"""Pathwise sPCE policy training for sequential Bayesian experimental design (§199 (a))."""
from collections.abc import Callable
import torch

from ..bayes import _policy_rollout_terms, policy_eig_bounds


def spce_policy_design(
    policy: torch.nn.Module,
    simulate: Callable[[torch.Tensor, torch.Tensor, torch.Generator | None], torch.Tensor],
    log_likelihood: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    prior_sample: Callable[[int, torch.Generator | None], torch.Tensor],
    *, T: int, L: int, n: int, steps: int, lr: float = 0.01,
    n_eval: int | None = None, generator: torch.Generator | None = None,
) -> dict[str, float | int | torch.Tensor]:
    """Train a sequential design policy by pathwise sPCE gradients (P7 gate §199 (a)).

    Training values in ``history`` are biased-low sPCE bounds (§196), not I_T; final
    bounds use fresh float64 Monte Carlo draws with SE from independent contrasts (§199 (d)).
    """
    if type(T) is not int or T < 1 or type(L) is not int or L < 1 or type(n) is not int or n < 2:
        raise ValueError("require int T >= 1, L >= 1, and n >= 2")
    if (type(steps) is not int or steps < 1 or isinstance(lr, bool)
            or not isinstance(lr, (int, float)) or lr != lr or abs(lr) == float("inf") or lr <= 0.0
            or (n_eval is not None and (type(n_eval) is not int or n_eval < 2))):
        raise ValueError("require int steps >= 1, finite lr > 0, and int n_eval >= 2")
    opt = torch.optim.Adam(policy.parameters(), lr=float(lr))
    history = torch.empty(steps, dtype=torch.float64)
    for step in range(steps):
        opt.zero_grad()
        z_pce, _ = _policy_rollout_terms(policy, simulate, log_likelihood, prior_sample, T, L, n, generator)
        mean_z = z_pce.mean()
        (-mean_z).backward()
        opt.step()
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
