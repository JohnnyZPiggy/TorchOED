"""Quantum measurement Fisher information, SLD bound, and certified setting allocation (§269–§270, §274)."""

import torch

from .causal import _away_step_fw, _eval_effect
from .solvers.interior_point import _interior_maximin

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


def apply_channel(
    rho: torch.Tensor, drho: torch.Tensor, kraus: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a CPTP channel defined by Kraus operators (r, d, d) to rho and drho (§270 (c))."""
    d = kraus.shape[-1]
    eye = torch.eye(d, dtype=kraus.dtype, device=kraus.device)
    if (torch.einsum("rji,rjk->ik", kraus.conj(), kraus) - eye).abs().max().item() > 1e-10:
        raise ValueError("Kraus operators do not satisfy sum K^dagger K = I within 1e-10.")
    rho_out = torch.einsum("rij,jk,rlk->il", kraus, rho, kraus.conj())
    drho_out = torch.einsum("rij,ajk,rlk->ail", kraus, drho, kraus.conj())
    return rho_out, drho_out


def povm_fisher(
    rho: torch.Tensor,
    drho: torch.Tensor,
    effects: torch.Tensor,
    *,
    confusion: torch.Tensor | None = None,
    zero_tol: float = 1e-14,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Outcome probabilities (S, O) and classical Fisher matrices (S, k, k) by §269 (a) and §270 (c).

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
    if confusion is not None:
        if confusion.ndim != 2 or confusion.shape[1] != effects.shape[1] or confusion.min().item() < 0.0 or (confusion.sum(dim=0) - 1.0).abs().max().item() > 1e-12:
            raise ValueError("confusion must be column-stochastic float64 of shape (O2, O).")
        probs = torch.einsum("mo,so->sm", confusion, probs)
        grads = torch.einsum("mo,soa->sma", confusion, grads)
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


def _eval_scenarios(m_mats: torch.Tensor, fishers: torch.Tensor, criterion: str) -> tuple[torch.Tensor, torch.Tensor]:
    chol = torch.linalg.cholesky(m_mats)
    m_inv = torch.cholesky_inverse(chol)
    if criterion == "A":
        return torch.diagonal(m_inv, dim1=-2, dim2=-1).sum(-1), -torch.einsum("lab,lsba->ls", m_inv @ m_inv, fishers)
    return -2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1), -torch.einsum("lab,lsba->ls", m_inv, fishers)


def robust_measurement_allocation(
    fishers: torch.Tensor,
    criterion: str = "A",
    *,
    mode: str = "average",
    prior: torch.Tensor | None = None,
    tol: float = 1e-6,
    max_iter: int = 2_000,
) -> dict[str, torch.Tensor | float | int | bool]:
    """Certified average- or worst-case setting allocation over finite scenarios (§270 (a)).

    The certificate holds at every iterate for the supplied finite scenarios only,
    evaluated in float64 without outward rounding, with no convergence claim.
    """
    if criterion not in ("A", "D") or mode not in ("average", "worst"):
        raise ValueError(f"Invalid criterion={criterion!r} or mode={mode!r}.")
    if mode == "worst" and prior is not None:
        raise ValueError("prior cannot be supplied when mode='worst'.")
    l_count, s_count, k = fishers.shape[0], fishers.shape[1], fishers.shape[2]
    if mode == "worst":
        def _oracle(w_cur: torch.Tensor, lam_cur: torch.Tensor):
            m_mats = torch.einsum("s,lsab->lab", w_cur, fishers)
            chol, info = torch.linalg.cholesky_ex(m_mats)
            if bool((info != 0).any()):
                return None
            m_inv = torch.cholesky_inverse(chol)
            u = torch.einsum("lab,lsbc->lsac", m_inv, fishers)
            if criterion == "A":
                v = -torch.diagonal(m_inv, dim1=-2, dim2=-1).sum(-1)
                g = torch.einsum("lab,lsba->ls", m_inv @ m_inv, fishers)
                h_mat = 2.0 * torch.einsum("l,lsab,ltba->st", lam_cur, torch.einsum("lsab,lbc->lsac", u, m_inv), u)
            else:
                v = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
                g = torch.einsum("lab,lsba->ls", m_inv, fishers)
                h_mat = torch.einsum("l,lsab,ltba->st", lam_cur, u, u)
            return v, g, 0.5 * (h_mat + h_mat.T)

        def _eval(wn: torch.Tensor, ln: torch.Tensor, _it: int):
            m_mats = torch.einsum("s,lsab->lab", wn, fishers)
            phi, g_min = _eval_scenarios(m_mats, fishers, criterion)
            val = phi.max().item()
            sigma = val if criterion == "A" else float(k)
            g_bar = ln @ g_min
            h = -g_bar
            gap = float(val - (ln @ phi).item()) + float(h.max().item() - (wn @ h).item())
            payload = {"weights": wn.clone(), "value": val, "gap": gap, "multipliers": ln.clone(), "sensitivities": g_bar.clone()}
            return -gap / sigma, gap <= tol * sigma, payload

        best, iters, reason = _interior_maximin(l_count, s_count, dtype=fishers.dtype, device=fishers.device,
                                                oracle=_oracle, evaluate=_eval, max_iter=max_iter)
        best["iterations"] = iters
        best["converged"] = reason == "certified"
        return best
    weights_l = torch.full((l_count,), 1.0 / l_count, dtype=torch.float64, device=fishers.device) if prior is None else torch.as_tensor(prior, dtype=torch.float64, device=fishers.device)
    if weights_l.ndim != 1 or weights_l.shape[0] != l_count or weights_l.min().item() < 0.0:
        raise ValueError("prior must be a nonnegative 1D tensor of length L.")
    weights_l = weights_l / weights_l.sum()
    w = torch.full((s_count,), 1.0 / s_count, dtype=torch.float64, device=fishers.device)
    best_rel, converged, it = float("inf"), False, 0
    best: dict[str, torch.Tensor | float | int | bool] = {}
    for it in range(max_iter + 1):
        m_mats = torch.einsum("s,lsab->lab", w, fishers)
        phi, g = _eval_scenarios(m_mats, fishers, criterion)
        val = (weights_l @ phi).item()
        sigma = val if criterion == "A" else float(k)
        g_bar = weights_l @ g
        h = -g_bar
        c = (w @ h).item()
        gap = float(h.max().item() - c)
        if gap / sigma < best_rel:
            best_rel = gap / sigma
            best = {"weights": w.clone(), "value": val, "gap": gap, "multipliers": weights_l.clone(), "sensitivities": g_bar.clone()}
        if gap <= tol * sigma:
            converged = True
            break
        if it == max_iter:
            break
        ratio = (h / c).clamp_min(0.0)
        w = w * (ratio.sqrt() if criterion == "A" else ratio)
        w = w / w.sum()
    best["iterations"] = it
    best["converged"] = converged
    return best


def affine_outcomes(effects: torch.Tensor, *, kraus: torch.Tensor | None = None,
                    confusion: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Affine outcome-0 model p_s(r) = a_s + b_s.r for one-qubit two-outcome settings (§274); float64, not outward-rounded."""
    if effects.ndim != 4 or effects.shape[1:] != (2, 2, 2):
        raise ValueError("effects must have shape (S, 2, 2, 2) for one-qubit two-outcome settings.")
    eye = torch.eye(2, dtype=effects.dtype, device=effects.device)
    if torch.linalg.eigvalsh(effects).min().item() < -1e-10 or (effects.sum(dim=1) - eye).abs().max().item() > 1e-10:
        raise ValueError("POVM effects must be PSD and sum to identity within 1e-10.")
    rho, drho = pauli_state(torch.zeros(3, dtype=torch.float64, device=effects.device), 1)
    if kraus is not None:
        rho, drho = apply_channel(rho, drho, kraus)
    probs = torch.einsum("ij,soji->so", rho, effects).real
    grads = torch.einsum("aij,soji->soa", drho, effects).real
    if confusion is not None:
        if (confusion.ndim != 2 or confusion.shape != (2, 2) or confusion.min().item() < 0.0
                or (confusion.sum(dim=0) - 1.0).abs().max().item() > 1e-12):
            raise ValueError("confusion must be column-stochastic float64 of shape (2, 2).")
        probs = torch.einsum("mo,so->sm", confusion, probs)
        grads = torch.einsum("mo,soa->sma", confusion, grads)
    return probs[:, 0], grads[:, 0]


def finite_shot_allocation(a: torch.Tensor, b: torch.Tensor, shots: int, *, alpha: float = 2.0,
                           tol: float = 1e-12, max_iter: int = 10_000) -> dict[str, torch.Tensor | float | int | bool]:
    """Finite-shot Bayes-risk interval [lower, upper] and allocation for ||r_hat - r||^2 under pi_alpha (§274).

    Applies to ||r_hat - r||^2 under pi_alpha only; float64, not outward-rounded; F_bar uses a 400-point midpoint rule; the interval is wide for small N.
    `upper` is the continuous-relaxation value, not an integer-risk bound; `counts_upper - lower` bounds the excess risk of `counts` (§274(g)). Remove deterministic settings (b_s = 0, a_s in {0, 1}) first.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or float(alpha) != float(alpha) or abs(float(alpha)) == float("inf") or float(alpha) <= 1.0:
        raise ValueError("alpha must be finite and > 1")
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError("shots must be an integer >= 1")
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64, device=a.device)
    dev, s_count, n_shots, al = a.device, a.shape[0], int(shots), float(alpha)
    eye3, h_u, j_pi = torch.eye(3, dtype=torch.float64, device=dev), 2.0 * al + 5.0, 2.0 * al * (al + 1.5) / (al - 1.0)
    b_norm, bb = b.norm(dim=-1), b[:, :, None] * b[:, None, :]
    d_s = a * (1.0 - a) - b_norm.square() / h_u
    a_u = n_shots * torch.where(d_s > 0.0, 1.0 / d_s.clamp_min(1e-300), torch.zeros_like(d_s))[:, None, None] * bb
    phi = (torch.arange(400, dtype=torch.float64, device=dev) + 0.5) * (torch.pi / 400.0) - 0.5 * torch.pi
    wt = torch.cos(phi).pow(2.0 * al + 3.0)
    wt = wt / wt.sum()
    p_st = a[:, None] + b_norm[:, None] * torch.sin(phi)[None, :]
    a_l = n_shots * (wt[None, :] / (p_st * (1.0 - p_st))).sum(dim=-1)[:, None, None] * bb

    def _solve(a_blk: torch.Tensor, inv_tau2: float):
        def _eval(xi: torch.Tensor):
            v, g, _ = _eval_effect(xi, [a_blk], [eye3], inv_tau2)
            return -v, g

        def _line(xi: torch.Tensor, d: torch.Tensor):
            h0, dm = inv_tau2 * eye3 + torch.tensordot(xi, a_blk, dims=([0], [0])), torch.tensordot(d, a_blk, dims=([0], [0]))
            def _dphi(t: float) -> float:
                ht = h0 + t * dm
                lm = torch.linalg.cholesky(0.5 * (ht + ht.T))
                return float((torch.cholesky_solve(torch.cholesky_solve(eye3, lm).T, lm) * dm).sum().item())
            return _dphi

        xi, neg_v, _, gap, iters = _away_step_fw(s_count, dev, _eval, _line, tol, max_iter)
        return xi, float(-neg_v), float(gap), iters

    w_u, upper, gap_u, it_u = _solve(a_u, h_u)
    _, l_min, gap_l, it_l = _solve(a_l, j_pi)
    raw = w_u * n_shots
    counts = torch.floor(raw).to(torch.long)
    rem = n_shots - int(counts.sum().item())
    if rem > 0:
        counts[torch.argsort(raw - counts.to(torch.float64), descending=True, stable=True)[:rem]] += 1
    xi_c = counts.to(torch.float64) / n_shots
    return {"weights": w_u, "upper": upper, "lower": l_min - gap_l, "counts": counts,
            "counts_upper": float(_eval_effect(xi_c, [a_u], [eye3], h_u)[0]),
            "counts_lower": float(_eval_effect(xi_c, [a_l], [eye3], j_pi)[0]),
            "iterations": it_u + it_l, "converged": bool(gap_u <= tol and gap_l <= tol)}
