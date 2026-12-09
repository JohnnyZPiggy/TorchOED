"""Kiefer Phi_q (q <= 0) optimality certificate and duality gap (§184)."""

import torch

from ..operators.information import weighted_information


def kiefer_certificate(
    F: torch.Tensor, weights: torch.Tensor, q: float, *, E: torch.Tensor | None = None
) -> dict[str, torch.Tensor | float]:
    """Evaluate §184 Kiefer Phi_q certificate for q <= 0 (q = 0 D, q = -1 A).

    Returns value <= V <= upper and efficiency_bound <= value / V for finite candidates.
    """
    M = weighted_information(F, weights)
    lam, U = torch.linalg.eigh(M)
    if (isinstance(q, bool) or not isinstance(q, (int, float))
            or q != q or abs(q) == float("inf") or q > 0.0 or float(lam.min()) <= 1e-12 * float(lam.max())):
        raise ValueError("kiefer_certificate requires finite q <= 0 and positive definite M(w)")
    p = M.shape[0]
    FU = F @ U
    if q < 0.0:
        S = float((lam**q).sum())
        value, pow_m = (S / p) ** (1.0 / q), lam ** (q - 1.0)
    else:
        S, value, pow_m = float(p), float(lam.log().mean().exp()), 1.0 / lam
    d = (FU.square() * pow_m).sum(dim=-1)
    dual = (value / S) * ((U * pow_m) @ U.mT)
    if E is None:
        upper = float(((F @ dual) * F).sum(dim=-1).max())
    else:
        if (not isinstance(E, torch.Tensor) or E.shape != (p, p)
                or not bool(torch.isfinite(E).all()) or not torch.allclose(E, E.mT, atol=1e-12, rtol=1e-12)):
            raise ValueError("E must be a finite symmetric PSD (p, p) tensor")
        E_sym = 0.5 * (E + E.mT)
        evals = torch.linalg.eigvalsh(E_sym)
        if float(evals.min()) < -1e-12 * float(evals.abs().max()):
            raise ValueError("E must be a finite symmetric PSD (p, p) tensor")
        if q < 0.0:
            s = (-float(q)) / (-float(q) + 1.0)
            tr_es = float(evals.clamp_min(0.0).pow(s).sum())
            if tr_es <= 0.0:
                raise ValueError("E must be nonzero PSD for q < 0")
            c = (p ** (1.0 - s) / tr_es) ** (1.0 / s)
        else:
            if float(evals.min()) <= 0.0:
                raise ValueError("E must be positive definite (det E > 0) for q == 0")
            c = float((-evals.log().mean()).exp()) / p
        upper = float(c * ((F @ E_sym) * F).sum(dim=-1).max())
    return {"value": value, "S": S, "sensitivities": d, "efficiency_bound": float(S / d.max()), "dual": dual, "upper": upper}
