"""Simplex, spectraplex, and entropic mirror-prox operators."""
import torch


def _project_simplex(a: torch.Tensor) -> torch.Tensor:
    u = torch.sort(a, descending=True).values
    cssv = torch.cumsum(u, dim=0) - 1.0
    k = torch.arange(1, a.numel() + 1, dtype=a.dtype, device=a.device)
    rho = int((u * k > cssv).nonzero()[-1].item())
    return (a - cssv[rho] / (rho + 1)).clamp(min=0.0)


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
