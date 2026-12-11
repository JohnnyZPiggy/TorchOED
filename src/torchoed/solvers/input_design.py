"""Frequency-domain D- and L-/c-optimal input spectra for SISO output-error models (§211, §217)."""

import torch


def _oe_gamma(om: torch.Tensor, b: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    nb, nf, dev = b.shape[0], f.shape[0], b.device
    kb = torch.arange(1, nb + 1, dtype=torch.float64, device=dev)
    zb = torch.exp((-1j) * om[:, None] * kb[None, :])
    if nf > 0:
        b_val = zb @ b.to(torch.complex128)
        kf = torch.arange(1, nf + 1, dtype=torch.float64, device=dev)
        zf = torch.exp((-1j) * om[:, None] * kf[None, :])
        f_val = 1.0 + zf @ f.to(torch.complex128)
        return torch.cat([zb / f_val[:, None], -zf * (b_val / (f_val * f_val))[:, None]], dim=1)
    return zb


def _bisect_l_step(
    chol: torch.Tensor, rj: torch.Tensor, sj: torch.Tensor, L_mat: torch.Tensor
) -> float:
    u = torch.linalg.solve_triangular(chol, torch.stack([rj, sj], dim=1), upper=False)
    evals, evecs = torch.linalg.eigh(u @ u.T)
    z = evecs.T @ torch.linalg.solve_triangular(chol, L_mat, upper=False)
    lam, b2 = evals.tolist(), (z * z).sum(dim=1).tolist()

    def _dphi(g: float) -> float:
        return -sum(bk * (lk - 1.0) / ((1.0 - g + g * lk) ** 2) for bk, lk in zip(b2, lam))

    hi = 1.0 - 1e-12
    if _dphi(hi) <= 0.0:
        return hi
    lo = 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _dphi(mid) <= 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def input_spectrum_design(
    b: torch.Tensor,
    f: torch.Tensor,
    *,
    omegas: torch.Tensor | None = None,
    n_grid: int = 256,
    sigma: float = 1.0,
    tol: float = 1e-6,
    max_iter: int = 100_000,
    criterion: str = "D",
    L: torch.Tensor | None = None,
    omega_c: float | None = None,
) -> dict[str, torch.Tensor | float | int]:
    """D-optimal (§211) or L-/c-optimal (§217) input spectrum for SISO OE model G = B/F.

    For ``criterion="L"`` (§217), runs unregularized Frank-Wolfe with exact line search
    and certifies the output via §217 (c); the iteration itself has no convergence proof.
    """
    if criterion not in ("D", "L"):
        raise ValueError(f"unknown criterion: {criterion!r}")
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

    L_mat: torch.Tensor | None = None
    if criterion == "L":
        if (L is None) == (omega_c is None):
            raise ValueError("criterion='L' requires exactly one of L or omega_c")
        if L is not None:
            if (
                L.ndim != 2 or L.dtype != torch.float64 or L.shape[0] != p or L.shape[1] < 1
                or not bool(torch.isfinite(L).all())
            ):
                raise ValueError("L must be finite float64 with shape (p, r), r >= 1")
            L_mat = L.to(device=dev)
        else:
            assert omega_c is not None
            oc_t = torch.tensor([float(omega_c)], dtype=torch.float64, device=dev)
            if not bool(torch.isfinite(oc_t).all()) or omega_c < 0.0 or omega_c > torch.pi:
                raise ValueError("omega_c must be finite in [0, pi]")
            gc = _oe_gamma(oc_t, b, f)[0]
            L_mat = gc.real[:, None] if omega_c in (0.0, torch.pi) else torch.stack([gc.real, gc.imag], dim=1)

    m = om.shape[0]
    gamma = _oe_gamma(om, b, f)
    r, s = gamma.real / sigma, gamma.imag / sigma

    w = torch.full((m,), 1.0 / m, dtype=torch.float64, device=dev)
    iters = 0
    if criterion == "D":
        def _step_stats(w_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            info_ = (r * w_vec[:, None]).T @ r + (s * w_vec[:, None]).T @ s
            chol_ = torch.linalg.cholesky(info_)
            yr = torch.linalg.solve_triangular(chol_, r.T, upper=False)
            ys = torch.linalg.solve_triangular(chol_, s.T, upper=False)
            return info_, chol_, (yr * yr).sum(dim=0) + (ys * ys).sum(dim=0)

        info, chol, d = _step_stats(w)
        eff = p / float(d.max())
        while iters < max_iter and eff < 1.0 - tol:
            w = w * (d / p)
            w = w / w.sum()
            iters += 1
            info, chol, d = _step_stats(w)
            eff = p / float(d.max())
        val = 2.0 * float(torch.log(torch.diagonal(chol)).sum())
    else:
        assert L_mat is not None
        def _l_stats(w_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
            info_ = (r * w_vec[:, None]).T @ r + (s * w_vec[:, None]).T @ s
            chol_ = torch.linalg.cholesky(info_)
            y = torch.cholesky_solve(L_mat, chol_)
            f_val = float((L_mat * y).sum())
            ry, sy = r @ y, s @ y
            return info_, chol_, f_val, (ry * ry).sum(dim=1) + (sy * sy).sum(dim=1)

        info, chol, val, d = _l_stats(w)
        eff = val / float(d.max())
        while iters < max_iter and eff < 1.0 - tol:
            j = int(torch.argmax(d))
            step = _bisect_l_step(chol, r[j], s[j], L_mat)
            w = (1.0 - step) * w
            w[j] = w[j] + step
            iters += 1
            info, chol, val, d = _l_stats(w)
            eff = val / float(d.max())

    amps = torch.where((om > 0.0) & (om < torch.pi), torch.sqrt(2.0 * w), torch.sqrt(w))
    return {
        "weights": w, "omegas": om, "information": info, "value": val,
        "efficiency_bound": eff, "amplitudes": amps, "iterations": iters,
    }
