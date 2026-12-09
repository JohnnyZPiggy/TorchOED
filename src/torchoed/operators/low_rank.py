"""Rank-one information-matrix update operators."""
import torch


def _d_rank_update(F, H, d, a, b, alpha):
    for u, step in ((F[a], alpha), (F[b], -alpha)):
        v = H @ u
        delta = 1 + step * (u @ v)
        if delta < 1e-8:
            return None, d
        d = d - (step / delta) * (F @ v).square()
        H = H - (step / delta) * torch.outer(v, v)
    return H, d


def _d_away_update(F, H, d, k, t):
    a, q = 1-t, 1+(d[k]-1)*t
    u = H @ F[k]
    g = F @ u
    return (H-(t/q)*torch.outer(u, u))/a, (d-(t/q)*g.square())/a


def _ai_away_update(F, B, state, k, t):
    H, R, s, tau = state
    u = H @ F[k]
    a, q = 1-t, 1+(F[k]@u-1)*t
    c = t/q
    g, b, gamma = R@F[k], R@(B@u), u@(B@u)
    return ((H-c*torch.outer(u, u))/a, (R-c*torch.outer(g, u))/a,
            (s-2*c*g*b+c*c*gamma*g.square())/a**2, (tau-c*gamma)/a)


def _ai_rank_update(F, B, state, receiver, donor, alpha):
    H, R, s, tau = state
    for u, delta in ((F[receiver], alpha), (F[donor], -alpha)):
        v = H @ u
        rho = 1 + delta * (u @ v)
        if rho < 1e-8:
            return None, R, s, tau
        k = delta / rho
        a, b, gamma = R @ u, R @ (B @ v), v @ B @ v
        H, R = H - k * torch.outer(v, v), R - k * torch.outer(a, v)
        s, tau = s - 2*k*a*b + k*k*gamma*a.square(), tau - k*gamma
    return H, R, s, tau
