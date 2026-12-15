"""Quantum measurement Fisher information, SLD bound, and certified setting allocation (§269)."""

import torch

_PAULI = torch.tensor(
    [
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, -1.0j], [1.0j, 0.0]],
        [[1.0, 0.0], [0.0, -1.0]],
    ],
    dtype=torch.complex128,
)


def pauli_state(theta: torch.Tensor, n_qubits: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Density matrix rho = 2^-n (I + sum_P theta_P P) and derivatives drho over non-identity Pauli strings."""
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    theta = torch.as_tensor(theta, dtype=torch.float64)
    expected = 4**n_qubits - 1
    if theta.ndim != 1 or theta.shape[0] != expected:
        raise ValueError(f"theta must be 1D of length {expected}, got {tuple(theta.shape)}")
    pauli = _PAULI.to(device=theta.device)
    ops = pauli
    for _ in range(n_qubits - 1):
        d = ops.shape[-1] * 2
        ops = torch.einsum("aij,bkl->abikjl", ops, pauli).reshape(-1, d, d)
    scale = float(2**n_qubits)
    drho = ops[1:] / scale
    rho = ops[0] / scale + torch.einsum("p,pij->ij", theta.to(torch.complex128), drho)
    if torch.linalg.eigvalsh(rho).min().item() < -1e-12:
        raise ValueError("State is not positive semidefinite (lambda_min(rho) < -1e-12).")
    return rho, drho


def pauli_settings(n_qubits: int = 1) -> torch.Tensor:
    """Effects of the 3^n local Pauli measurement settings, shape (3^n, 2^n, 2^n, 2^n)."""
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    eye = _PAULI[0]
    axes = _PAULI[1:]
    base = torch.stack([(eye + axes) * 0.5, (eye - axes) * 0.5], dim=1)
    eff = base
    for _ in range(n_qubits - 1):
        s, o, d = eff.shape[0] * 3, eff.shape[1] * 2, eff.shape[2] * 2
        eff = torch.einsum("soij,tpkl->stopikjl", eff, base).reshape(s, o, d, d)
    return eff


def povm_fisher(
    rho: torch.Tensor,
    drho: torch.Tensor,
    effects: torch.Tensor,
    *,
    zero_tol: float = 1e-14,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Outcome probabilities (S, O) and classical Fisher matrices (S, k, k) by §269 (a).

    ``zero_tol`` is a numerical convention for omitting zero-probability outcomes, not a certificate.
    """
    if effects.ndim != 4:
        raise ValueError(f"effects must have shape (S, O, d, d), got {tuple(effects.shape)}")
    d = effects.shape[-1]
    if torch.linalg.eigvalsh(effects).min().item() < -1e-10:
        raise ValueError("POVM effect is not positive semidefinite (lambda_min < -1e-10).")
    eye = torch.eye(d, dtype=effects.dtype, device=effects.device)
    if (effects.sum(dim=1) - eye).abs().max().item() > 1e-10:
        raise ValueError("POVM effects do not sum to identity within 1e-10.")
    probs = torch.einsum("ij,soji->so", rho, effects).real
    grads = torch.einsum("aij,soji->soa", drho, effects).real
    zero = probs <= zero_tol
    if zero.any() and grads[zero].abs().max().item() > zero_tol:
        raise ValueError("Zero-probability outcome has nonzero derivative; no finite Fisher matrix.")
    inv_p = torch.where(zero, torch.zeros_like(probs), 1.0 / torch.where(zero, torch.ones_like(probs), probs))
    fishers = torch.einsum("soa,sob,so->sab", grads, grads, inv_p)
    return probs, fishers


def sld_fisher(rho: torch.Tensor, drho: torch.Tensor, *, zero_tol: float = 1e-14) -> torch.Tensor:
    """SLD quantum Fisher information matrix J (k, k) by §269 (c)."""
    lam, u = torch.linalg.eigh(rho)
    d_mat = torch.einsum("ij,ajk,kl->ail", u.conj().T, drho, u)
    denom = lam[:, None] + lam[None, :]
    ker = denom <= zero_tol
    if ker.any() and d_mat[:, ker].abs().max().item() > zero_tol:
        raise ValueError("Kernel-kernel block of drho exceeds zero_tol; SLD Fisher matrix is not finite.")
    inv_d = torch.where(ker, torch.zeros_like(denom), 2.0 / torch.where(ker, torch.ones_like(denom), denom))
    j_mat = torch.einsum("aij,bij->ab", d_mat.conj() * inv_d, d_mat).real
    return 0.5 * (j_mat + j_mat.T)


def measurement_allocation(
    fishers: torch.Tensor,
    criterion: str = "D",
    *,
    tol: float = 1e-8,
    max_iter: int = 20_000,
) -> dict[str, torch.Tensor | float | int | bool]:
    """Certified D- or A-optimal setting allocation over PSD Fisher matrices (§269 (d)).

    The efficiency bound 1 / max_s psi_s is valid at every iterate, evaluated in float64 without
    outward rounding, local to the supplied state, with no convergence claim.
    """
    if criterion not in ("D", "A"):
        raise ValueError(f"criterion must be 'D' or 'A', got {criterion!r}")
    s_count, k = fishers.shape[0], fishers.shape[1]
    w = torch.full((s_count,), 1.0 / s_count, dtype=torch.float64, device=fishers.device)
    best_eff = -1.0
    best: dict[str, torch.Tensor | float | int | bool] = {}
    converged = False
    it = 0
    for it in range(max_iter + 1):
        m_mat = torch.einsum("s,sab->ab", w, fishers)
        chol = torch.linalg.cholesky(m_mat)
        m_inv = torch.cholesky_inverse(chol)
        if criterion == "D":
            val = (2.0 * torch.log(torch.diagonal(chol)).sum()).item()
            psi = torch.einsum("ab,sba->s", m_inv, fishers) / k
        else:
            tr_inv = torch.diagonal(m_inv).sum()
            val = tr_inv.item()
            psi = torch.einsum("ab,sba->s", m_inv @ m_inv, fishers) / tr_inv
        eff = (1.0 / psi.max()).item()
        if eff > best_eff:
            best_eff = eff
            best = {
                "weights": w.clone(),
                "information": m_mat,
                "value": val,
                "efficiency_bound": eff,
                "sensitivity": psi,
            }
        if eff >= 1.0 - tol:
            converged = True
            break
        if it < max_iter:
            step = psi.clamp_min(0.0) if criterion == "D" else psi.clamp_min(0.0).sqrt()
            w = w * step
            w = w / w.sum()
    best["iterations"] = it
    best["converged"] = converged
    return best
