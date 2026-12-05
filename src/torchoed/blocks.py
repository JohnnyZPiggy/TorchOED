"""Incomplete block design diagnostics and cyclic constructions."""

import torch
import torch.nn.functional as F

from .d_optimal_design import optimal_design
from .features import effects_coding


def block_design_diagnostics(
    design: torch.Tensor, v: int
) -> dict[str, torch.Tensor | float | bool]:
    """Compute incidence, concurrence, information matrix, and canonical efficiencies."""
    if isinstance(v, bool) or not isinstance(v, int) or v < 2:
        raise ValueError("v must be an integer >= 2")
    if design.dtype != torch.int64 or design.ndim != 2 or design.shape[0] < 1 or design.shape[1] < 2:
        raise ValueError("design must be a 2-D int64 tensor with b >= 1 and k >= 2")
    if bool((design < 0).any()) or bool((design >= v).any()):
        raise ValueError("design entries must be in 0..v-1")

    incidence = F.one_hot(design, num_classes=v).sum(dim=1).T.contiguous().to(torch.int64)
    replications = incidence.sum(dim=1)
    if bool((replications == 0).any()):
        raise ValueError("every treatment must occur at least once")

    concurrence = incidence @ incidence.T
    r_f = replications.to(torch.float64)
    C = torch.diag(r_f) - concurrence.to(torch.float64) / float(design.shape[1])
    inv_sqrt_r = r_f.rsqrt()
    efficiency_factors = torch.linalg.eigvalsh(C * inv_sqrt_r[:, None] * inv_sqrt_r[None, :])[1:]

    connected = bool(efficiency_factors[0].item() > 1e-10)
    if connected:
        a_eff = float((v - 1) / (1.0 / efficiency_factors).sum().item())
        d_eff = float(torch.exp(torch.log(efficiency_factors).mean()).item())
        e_eff = float(efficiency_factors[0].item())
    else:
        a_eff = d_eff = e_eff = 0.0

    off_diag = concurrence[~torch.eye(v, dtype=torch.bool, device=design.device)]
    is_bibd = bool(
        (incidence <= 1).all()
        and (replications == replications[0]).all()
        and (off_diag == off_diag[0]).all()
    )
    return {
        "incidence": incidence,
        "replications": replications,
        "concurrence": concurrence,
        "C": C,
        "efficiency_factors": efficiency_factors,
        "A_efficiency": a_eff,
        "D_efficiency": d_eff,
        "E_efficiency": e_eff,
        "connected": connected,
        "is_bibd": is_bibd,
    }


def cyclic_block_design(v: int, initial_blocks: list[list[int]]) -> torch.Tensor:
    """Develop initial blocks cyclically modulo v into a (v * len(initial_blocks), k) int64 tensor."""
    if isinstance(v, bool) or not isinstance(v, int) or v < 2:
        raise ValueError("v must be an integer >= 2")
    if not initial_blocks or len(initial_blocks[0]) < 2:
        raise ValueError("initial_blocks must be non-empty with block size k >= 2")
    k = len(initial_blocks[0])
    for block in initial_blocks:
        if len(block) != k or len(set(block)) != k:
            raise ValueError("all initial blocks must have equal size k with distinct entries")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 or x >= v for x in block):
            raise ValueError("initial block entries must be integers in 0..v-1")
    shifts = torch.arange(v, dtype=torch.int64)[:, None]
    return torch.cat([(torch.tensor(b, dtype=torch.int64)[None, :] + shifts) % v for b in initial_blocks], dim=0)


def block_design(
    v: int, b: int, k: int, criterion: str = "D", *, generator: torch.Generator | None = None
) -> dict[str, object]:
    """Construct a block design by reusing blocked optimal_design on a pool where each treatment
    is repeated b times; the returned design is not guaranteed to be a BIBD."""
    if not (2 <= k <= v) or b < 1:
        raise ValueError("require 2 <= k <= v and b >= 1")
    codes = torch.arange(v).repeat_interleave(b)
    result = optimal_design(effects_coding(codes, v), b * k, criterion=criterion, blocks=[k] * b, generator=generator)
    design = (result["ids"] // b).reshape(b, k)
    return {"design": design, "diagnostics": block_design_diagnostics(design, v), "objective": result["objective"]}


def _alpha_efficiency_factors(alpha: torch.Tensor, s: int) -> torch.Tensor:
    """DFT efficiency spectrum of a generating array alpha (k, r) over Z_s (P4_GATE §170)."""
    k, r = alpha.shape
    freqs = torch.arange(s, dtype=torch.float64)[:, None, None]
    angles = (-2.0 * torch.pi / s) * freqs * alpha.to(torch.float64)
    V = torch.polar(torch.ones_like(angles), angles)
    E = torch.eye(k, dtype=torch.complex128) - (V @ V.mH) / float(r * k)
    return torch.linalg.eigvalsh(E).reshape(-1).sort().values[1:]


def alpha_design(
    v: int,
    k: int,
    r: int,
    *,
    alpha: torch.Tensor | None = None,
    restarts: int = 8,
    max_iter: int = 100,
    generator: torch.Generator | None = None,
) -> dict[str, object]:
    """Resolvable alpha-design (P4_GATE §170): v = s*k treatments in r replicates of s blocks of size k."""
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (v, k, r)):
        raise ValueError("v, k, r must be integers")
    if k < 2 or v % k != 0 or v // k < 2 or r < 2:
        raise ValueError("require k >= 2, v % k == 0, v // k >= 2, and r >= 2")
    s = v // k
    upper_bound = float(v * (k - 1)) / float(k * (v - 1))

    def _eval(arr: torch.Tensor) -> tuple[torch.Tensor, float]:
        eigs = _alpha_efficiency_factors(arr, s)
        a_eff = float((v - 1) / (1.0 / eigs).sum().item()) if float(eigs[0].item()) > 1e-10 else 0.0
        return eigs, a_eff

    if alpha is not None:
        if (
            not isinstance(alpha, torch.Tensor)
            or alpha.dtype != torch.int64
            or alpha.shape != (k, r)
            or bool((alpha < 0).any())
            or bool((alpha >= s).any())
        ):
            raise ValueError("alpha must be an int64 tensor of shape (k, r) with entries in 0..s-1")
        best_alpha = alpha.to(device="cpu").clone()
        best_eigs, best_eff = _eval(best_alpha)
        iterations = 0
    else:
        best_alpha = None
        best_eigs = None
        best_eff = -1.0
        iterations = 0
        for restart in range(restarts):
            cur = torch.zeros((k, r), dtype=torch.int64)
            if restart > 0:
                cur[1:, 1:] = torch.randint(0, s, (k - 1, r - 1), dtype=torch.int64, generator=generator)
            cur_eigs, cur_eff = _eval(cur)
            for _ in range(max_iter):
                iterations += 1
                improved = False
                for i in range(1, k):
                    for j in range(1, r):
                        orig_val = int(cur[i, j].item())
                        best_val = orig_val
                        cand_eff = cur_eff
                        cand_eigs = cur_eigs
                        for val in range(s):
                            if val == orig_val:
                                continue
                            cur[i, j] = val
                            eigs, eff = _eval(cur)
                            if eff > cand_eff + 1e-12:
                                cand_eff = eff
                                cand_eigs = eigs
                                best_val = val
                        cur[i, j] = best_val
                        if best_val != orig_val:
                            cur_eff = cand_eff
                            cur_eigs = cand_eigs
                            improved = True
                if not improved:
                    break
            if best_alpha is None or cur_eff > best_eff:
                best_alpha = cur.clone()
                best_eigs = cur_eigs
                best_eff = cur_eff

    shifts = torch.arange(s, dtype=torch.int64)[None, :, None]
    offsets = torch.arange(k, dtype=torch.int64)[None, None, :] * s
    blocks = (offsets + (best_alpha.T[:, None, :] + shifts) % s).reshape(r * s, k)
    replicate = torch.arange(r, dtype=torch.int64).repeat_interleave(s)
    return dict(
        blocks=blocks,
        replicate=replicate,
        alpha=best_alpha,
        efficiency_factors=best_eigs,
        A_efficiency=best_eff,
        upper_bound=upper_bound,
        ratio=best_eff / upper_bound,
        iterations=iterations,
    )
