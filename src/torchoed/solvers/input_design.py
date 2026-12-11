"""Frequency-domain D-optimal input spectrum for SISO output-error models (§211)."""

import torch


def input_spectrum_design(
    b: torch.Tensor,
    f: torch.Tensor,
    *,
    omegas: torch.Tensor | None = None,
    n_grid: int = 256,
    sigma: float = 1.0,
    tol: float = 1e-6,
    max_iter: int = 100_000,
) -> dict[str, torch.Tensor | float | int]:
    """D-optimal input spectrum for SISO OE model G = B/F via multiplicative updates (§211)."""
    if (
        b.ndim != 1 or f.ndim != 1 or b.dtype != torch.float64 or f.dtype != torch.float64
        or b.shape[0] < 1 or not bool(torch.isfinite(b).all()) or not bool(torch.isfinite(f).all())
        or sigma <= 0.0 or n_grid < 1
    ):
        raise ValueError("invalid b, f, sigma, or n_grid")
    nb, nf, dev = b.shape[0], f.shape[0], b.device
    p = nb + nf
    if nf > 0:
        comp = torch.zeros((nf, nf), dtype=torch.float64, device=dev)
        comp[0], comp[1:, :-1] = -f, torch.eye(nf - 1, dtype=torch.float64, device=dev)
        if float(torch.linalg.eigvals(comp).abs().max()) >= 1.0:
            raise ValueError("F polynomial must be stable (all roots |z| < 1)")
    if omegas is None:
        om = torch.pi * (torch.arange(1, n_grid + 1, dtype=torch.float64, device=dev) - 0.5) / n_grid
    else:
        if (
            omegas.ndim != 1 or omegas.dtype != torch.float64 or omegas.shape[0] < 1
            or not bool(torch.isfinite(omegas).all())
            or bool(torch.any((omegas < 0.0) | (omegas > torch.pi)))
        ):
            raise ValueError("omegas must be 1-D finite float64 in [0, pi]")
        om = omegas.to(device=dev)

    m = om.shape[0]
    kb = torch.arange(1, nb + 1, dtype=torch.float64, device=dev)
    zb = torch.exp((-1j) * om[:, None] * kb[None, :])
    b_val = zb @ b.to(torch.complex128)
    if nf > 0:
        kf = torch.arange(1, nf + 1, dtype=torch.float64, device=dev)
        zf = torch.exp((-1j) * om[:, None] * kf[None, :])
        f_val = 1.0 + zf @ f.to(torch.complex128)
        gamma = torch.cat([zb / f_val[:, None], -zf * (b_val / (f_val * f_val))[:, None]], dim=1)
    else:
        gamma = zb
    r, s = gamma.real / sigma, gamma.imag / sigma

    def _step_stats(w_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        info = (r * w_vec[:, None]).T @ r + (s * w_vec[:, None]).T @ s
        chol = torch.linalg.cholesky(info)
        yr = torch.linalg.solve_triangular(chol, r.T, upper=False)
        ys = torch.linalg.solve_triangular(chol, s.T, upper=False)
        return info, chol, (yr * yr).sum(dim=0) + (ys * ys).sum(dim=0)

    w = torch.full((m,), 1.0 / m, dtype=torch.float64, device=dev)
    info, chol, d = _step_stats(w)
    eff = p / float(d.max())
    iters = 0
    while iters < max_iter and eff < 1.0 - tol:
        w = w * (d / p)
        w = w / w.sum()
        iters += 1
        info, chol, d = _step_stats(w)
        eff = p / float(d.max())

    val = 2.0 * float(torch.log(torch.diagonal(chol)).sum())
    amps = torch.where((om > 0.0) & (om < torch.pi), torch.sqrt(2.0 * w), torch.sqrt(w))
    return {
        "weights": w, "omegas": om, "information": info, "value": val,
        "efficiency_bound": eff, "amplitudes": amps, "iterations": iters,
    }
