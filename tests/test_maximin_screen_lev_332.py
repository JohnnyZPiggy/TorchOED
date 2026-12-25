"""Tests for §332 leverage-based safe screening for maximin A and I (#2339)."""
from __future__ import annotations

import pytest
import torch

from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_screen_lev


def test_screen_lev_exact_oracle() -> None:
    h = 0.1
    f = torch.tensor([[h**-2, 0.0], [0.0, 1.0], [0.1, 0.0]], dtype=torch.float64)
    F = f.unsqueeze(0).expand(2, -1, -1).contiguous()
    w_star = torch.tensor([h**2 / (1.0 + h**2), 1.0 / (1.0 + h**2), 0.0], dtype=torch.float64)
    w = 0.999 * w_star + 0.001 / 3.0
    M = torch.einsum("kmi,m,kmj->kij", F, w, F)
    Minv = torch.linalg.inv(M)
    values = Minv.diagonal(dim1=-2, dim2=-1).sum(-1)
    Mf = torch.einsum("kij,kmj->kmi", Minv, F)
    sens = Mf.square().sum(-1)
    lev = (F * Mf).sum(-1)
    local = torch.full((2,), (1.0 + h**2) ** 2, dtype=torch.float64)
    bounds = torch.ones(2, dtype=torch.float64)
    lam = torch.tensor([0.5, 0.5], dtype=torch.float64)
    mask = _maximin_screen_lev(sens, values, local, bounds, lam, lambda idx: lev[:, idx])
    assert not bool(mask[0]) and not bool(mask[1])
    assert bool(mask[2])


@pytest.mark.parametrize("crit", ["A", "I"])
def test_screen_lev_random_safety(crit: str) -> None:
    gen = torch.Generator().manual_seed(0)
    F = torch.randn((3, 40, 2), generator=gen, dtype=torch.float64)
    B = (torch.eye(2, dtype=torch.float64) + torch.diag(torch.tensor([0.5, 0.0], dtype=torch.float64))).expand(3, 2, 2).clone() if crit == "I" else None
    ref = maximin_design(F, crit, B=B, method="interior", tol=1e-10, screen=False)
    res = maximin_design(F, crit, B=B, method="interior", tol=1e-8, screen=True)
    assert res["reason"] == "certified"
    rb = res.get("ratio_bound_certified", res["ratio_bound"])
    rb_ref = ref.get("ratio_bound_certified", ref["ratio_bound"])
    assert abs(rb - rb_ref) <= 1e-7
    w_ref, lam = ref["weights"], ref["lam"]
    M = torch.einsum("kmi,m,kmj->kij", F, w_ref, F)
    Minv = torch.linalg.inv(M)
    Mf = torch.einsum("kij,kmj->kmi", Minv, F)
    lev = (F * Mf).sum(-1)
    if crit == "A":
        values = Minv.diagonal(dim1=-2, dim2=-1).sum(-1)
        sens = Mf.square().sum(-1)
    else:
        values = torch.einsum("kij,kji->k", B, Minv)
        sens = torch.einsum("kmi,kij,kmj->km", Mf, B, Mf)
    local = values * ref["worst_efficiency_lower"]
    bounds = torch.ones(3, dtype=torch.float64)
    mask = _maximin_screen_lev(sens, values, local, bounds, lam, lambda idx: lev[:, idx])
    assert not bool((mask & (w_ref > 1e-7)).any())


def test_screen_lev_lazy_equivalence_oracle() -> None:
    gen = torch.Generator().manual_seed(1)
    F = torch.randn((3, 200, 2), generator=gen, dtype=torch.float64)
    w = torch.full((200,), 1.0 / 200.0, dtype=torch.float64)
    M = torch.einsum("kmi,m,kmj->kij", F, w, F)
    Minv = torch.linalg.inv(M)
    values = Minv.diagonal(dim1=-2, dim2=-1).sum(-1)
    Mf = torch.einsum("kij,kmj->kmi", Minv, F)
    sens = Mf.square().sum(-1)
    lev = (F * Mf).sum(-1)
    local = values * 0.9
    bounds = torch.ones(3, dtype=torch.float64)
    lam = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    C = (lam * values / local).sum()
    S = ((lam / local)[:, None] * sens).sum(0).max()
    T = (values / (bounds * local)).max()
    Bl = C * C / S
    G = (T - Bl).clamp_min(0.0)
    first = (sens / (bounds * local)[:, None]).amax(0).sqrt()
    thr = Bl.sqrt() * (1.0 - 1e-12)
    expected = first + (G * lev.amax(0)).sqrt() < thr
    seen: list[torch.Tensor] = []
    mask = _maximin_screen_lev(sens, values, local, bounds, lam, lambda idx: (seen.append(idx.clone()), lev[:, idx])[1])
    assert torch.equal(mask, expected)
    assert len(seen) == 1
    assert torch.equal(seen[0], torch.nonzero(first < thr).flatten())
