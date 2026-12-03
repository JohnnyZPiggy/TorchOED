"""Williams crossover designs and first-order carryover counts."""

import torch


def williams_design(t: int) -> torch.Tensor:
    """Construct a Williams crossover design balanced for first-order carryover."""
    if isinstance(t, bool) or not isinstance(t, int) or t < 2:
        raise ValueError("t must be an integer >= 2")
    base = [0] + [x for i in range(1, t) for x in (i, t - i)]
    s = torch.tensor(base[:t], dtype=torch.int64)
    rows = (s[None, :] + torch.arange(t, dtype=torch.int64)[:, None]) % t
    return rows if t % 2 == 0 else torch.cat([rows, rows.flip(1)], dim=0)


def carryover_counts(design: torch.Tensor, t: int) -> torch.Tensor:
    """Count consecutive treatment pairs [a, c] where c immediately follows a in a row."""
    if isinstance(t, bool) or not isinstance(t, int) or t < 2:
        raise ValueError("t must be an integer >= 2")
    if design.dtype != torch.int64 or design.ndim != 2:
        raise ValueError("design must be a 2-D int64 tensor")
    if bool((design < 0).any()) or bool((design >= t).any()):
        raise ValueError("design entries must be in 0..t-1")
    pairs = design[:, :-1] * t + design[:, 1:]
    return torch.bincount(pairs.reshape(-1), minlength=t * t).reshape(t, t).to(torch.int64)
