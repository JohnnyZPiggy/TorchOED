"""Restricted-Newton A/I finish with full-set certificate on the §252 certified support."""

import torch

from .approximate import approximate_design
from .differentiable import linear_optimal_layer


def linear_newton_finish(
    F: torch.Tensor,
    W: torch.Tensor | None = None,
    *,
    tol: float = 1e-12,
    max_iter: int = 100_000,
    newton_steps: int = 30,
) -> dict[str, torch.Tensor | bool | float | int]:
    """Refine a §252 certified A/I design by restricted Newton on its support (§252 (a), (c)).

    Evaluates the full-set efficiency certificate for both the first-order design and the
    restricted-Newton iterate and returns the better one. No termination guarantee is claimed
    for the Newton switch.
    """
    if type(newton_steps) is not int or newton_steps < 0:
        raise ValueError("newton_steps must be a nonnegative integer")

    F_det = F.detach()
    W_det = None if W is None else W.detach()
    criterion = "A" if W_det is None else "I"

    with torch.no_grad():
        layer = linear_optimal_layer(F_det, W_det, tol=tol, max_iter=max_iter)
        w0 = layer["weights"]
        beta0 = float(
            approximate_design(F_det, criterion, B=W_det, max_iter=0, initial_weights=w0)[
                "efficiency_bound"
            ]
        )
        if not layer["certified"] or newton_steps == 0:
            return {
                "weights": w0,
                "efficiency_bound": beta0,
                "finished": False,
                "support": layer["support"] if layer["certified"] else None,
                "newton_steps": 0,
                "first_order_efficiency": beta0,
            }

        support = layer["support"]
        Fs = F_det[support]
        s = Fs.shape[0]
        moment = (
            torch.eye(F_det.shape[1], dtype=F_det.dtype, device=F_det.device)
            if W_det is None
            else W_det
        )
        v = w0[support]
        v = v / v.sum()
        steps_used = 0
        aborted = False
        try:
            M = Fs.mT @ (v[:, None] * Fs)
            B = torch.cholesky_inverse(torch.linalg.cholesky(M))
            C = B @ moment @ B
            mu = (moment * B).sum()
            psi = ((Fs @ C) * Fs).sum(1)
            for _ in range(newton_steps):
                if float((psi - mu).abs().max()) <= 1e-15 * float(mu) * s:
                    break
                H = 2.0 * (Fs @ B @ Fs.mT) * (Fs @ C @ Fs.mT)
                J = H.new_ones((s + 1, s + 1))
                J[:-1, :-1] = -H
                J[:-1, -1] = -1.0
                J[-1, -1] = 0.0
                rhs = torch.cat((mu - psi, (1.0 - v.sum()).reshape(1)))
                delta = torch.linalg.solve(J, rhs)
                v_next = v + delta[:-1]
                if bool((v_next <= 0).any()) or not bool(torch.isfinite(v_next).all()):
                    aborted = True
                    break
                v = v_next
                mu = mu + delta[-1]
                steps_used += 1
                M = Fs.mT @ (v[:, None] * Fs)
                B = torch.cholesky_inverse(torch.linalg.cholesky(M))
                C = B @ moment @ B
                psi = ((Fs @ C) * Fs).sum(1)
        except torch.linalg.LinAlgError:
            aborted = True

        if not aborted:
            v = v / v.sum()
            w_hat = torch.zeros_like(w0)
            w_hat[support] = v
            beta_hat = float(
                approximate_design(F_det, criterion, B=W_det, max_iter=0, initial_weights=w_hat)[
                    "efficiency_bound"
                ]
            )
            if beta_hat >= beta0:
                return {
                    "weights": w_hat,
                    "efficiency_bound": beta_hat,
                    "finished": True,
                    "support": support,
                    "newton_steps": steps_used,
                    "first_order_efficiency": beta0,
                }

        return {
            "weights": w0,
            "efficiency_bound": beta0,
            "finished": False,
            "support": support,
            "newton_steps": steps_used,
            "first_order_efficiency": beta0,
        }
