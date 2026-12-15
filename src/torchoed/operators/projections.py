"""Simplex, spectraplex, and entropic mirror-prox operators."""
import torch


def _project_simplex(a: torch.Tensor) -> torch.Tensor:
    descending = a.sort(descending=True).values
    counts = torch.arange(1, len(a) + 1, dtype=a.dtype, device=a.device)
    # The largest prefix excess is the simplex threshold without a host index.
    threshold = ((descending.cumsum(0) - 1) / counts).max()
    return (a - threshold).clamp_min(0)


def _project_spectraplex(A: torch.Tensor) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(0.5 * (A + A.T))
    return (vecs * _project_simplex(vals)) @ vecs.T


def _entropic_prox(u: torch.Tensor, G: torch.Tensor, eta: float, gw: torch.Tensor, Mw: torch.Tensor):
    un = u + eta * gw
    un = un - un.max()
    Gn = 0.5 * ((G - eta * Mw) + (G - eta * Mw).T)
    lam, Q = torch.linalg.eigh(Gn)
    lam = lam - lam[-1]
    Gn = (Q * lam) @ Q.T
    return un, Gn, torch.softmax(un, dim=0), (Q * torch.softmax(lam, dim=0)) @ Q.T


def _w_entropic_prox(w: torch.Tensor, a: torch.Tensor, delta: float) -> torch.Tensor:
    N = w.numel()
    floor = delta / N
    log_q = torch.log(w) - a
    q = torch.exp(log_q - log_q.max())
    q_s = torch.sort(q, descending=True).values
    cs = torch.cumsum(q_s, dim=0)
    rem = 1.0 - (N - torch.arange(1, N + 1, dtype=w.dtype, device=w.device)) * floor
    tau_cand = rem / cs
    k_star = int((tau_cand * q_s > floor).sum().item())
    return torch.clamp(tau_cand[max(k_star, 1) - 1] * q, min=floor)
