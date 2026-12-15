"""Interior-point search for the KL-ball robust Bayes decision rule; certified by docs/P13_GATE.md §261."""
import torch

from .linear_program import _max_step


def _kl_rule(
    prior: torch.Tensor, P: torch.Tensor, loss: torch.Tensor, radius: float, evaluate, *, max_iter: int = 80,
) -> int:
    """Minimise eta*radius + eta*log sum_k p_k exp(r_k(z)/eta) over rules z (Y, J) and eta > 0.

    Calls evaluate(z, pi) once per iterate and stops when it returns True. pi lies in the KL ball. Makes no convergence claim.
    P must have no zero column. Returns the number of iterations.
    """
    K, Y = P.shape
    J, n = loss.shape[0], Y * loss.shape[0]
    scale = loss.max().clamp_min(1e-300)
    R = (P[:, :, None] * (loss.T / scale)[:, None, :]).reshape(K, n)
    W, lp = P.amax(dim=0).repeat_interleave(J), prior.log()
    z, eta, mu = prior.new_full((n,), 1.0 / J), prior.new_tensor(1.0), 0.1 / J
    s, se = mu * W / z, mu / eta

    def rowsum(v: torch.Tensor) -> torch.Tensor:
        return v.reshape(Y, J).sum(1)

    def merit(z: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        return eta * radius + eta * torch.logsumexp(lp + (R @ z) / eta, 0) - mu * (W @ z.log()) - mu * eta.log()

    for it in range(max_iter):
        r = R @ z
        lq = torch.log_softmax(lp + r / eta, 0)
        pi = lq.exp()
        kl = (pi * (lq - lp)).sum()
        if evaluate(z.reshape(Y, J), prior + (radius / kl.clamp_min(1e-300)).clamp_max(1.0) * (pi - prior)):
            return it
        C = torch.diag(pi.sqrt()) - pi[:, None] * pi.sqrt()[None, :]
        Uz, Ue = (R.T @ C) / eta.sqrt(), -((r / eta) @ C) / eta.sqrt()
        D, De = z / s, eta / se
        DY, UD = rowsum(D), Uz * D[:, None]
        EU = UD.reshape(Y, J, K).sum(1)
        G = torch.eye(K, dtype=P.dtype, device=P.device) + Uz.T @ UD - (EU / DY[:, None]).T @ EU + De * Ue[:, None] * Ue[None, :]
        L, info = torch.linalg.cholesky_ex(0.5 * (G + G.T))
        if int(info.item()) != 0:
            return it

        def project(v: torch.Tensor) -> torch.Tensor:
            return D * (v - (rowsum(D * v) / DY).repeat_interleave(J))

        bz, be = mu * W / z - R.T @ pi, mu / eta - radius + kl
        z0, e0 = project(bz), De * be
        t = torch.cholesky_solve((Uz.T @ z0 + Ue * e0).unsqueeze(1), L).squeeze(1)
        dz, de = z0 - project(Uz @ t), e0 - De * (Ue @ t)
        dec = float((bz @ dz + be * de).item())
        if dec != dec:
            return it
        ds, dse = mu * W / z - s - s * dz / z, mu / eta - se - se * de / eta
        a = min(1.0, 0.99 * _max_step(z, dz), 0.99 * _max_step(eta[None], de[None]))
        ad = min(1.0, 0.99 * _max_step(s, ds), 0.99 * _max_step(se[None], dse[None]))
        m0 = merit(z, eta)
        for _ in range(30):
            if float((merit(z + a * dz, eta + a * de) - m0).item()) <= -1e-4 * a * dec + 1e-14:
                break
            a *= 0.5
        z = z + a * dz
        z, eta = z / rowsum(z).repeat_interleave(J), eta + a * de
        s = torch.minimum(torch.maximum(s + ad * ds, mu * W / z * 1e-8), mu * W / z * 1e8)
        se = torch.minimum(torch.maximum(se + ad * dse, mu / eta * 1e-8), mu / eta * 1e8)
        if dec <= mu:
            mu = max(0.03 * mu, 1e-16)
    return max_iter
