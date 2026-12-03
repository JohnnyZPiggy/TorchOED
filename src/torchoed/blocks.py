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
