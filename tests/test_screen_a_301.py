"""Tests for §301 sharp safe A-optimal candidate screening in screen_kiefer(r=1)."""
import torch

from torchoed import approximate_design
from torchoed.certificates.screening import screen_kiefer
from torchoed.operators.information import _gram


def _screen_a_190(F: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    lam, U = torch.linalg.eigh(_gram(F, w))
    S = (lam ** -1.0).sum()
    FU2 = (F @ U).square()
    d = (FU2 * (lam ** -2.0)).sum(dim=-1)
    D, row_norms2 = d.max(), F.square().sum(dim=-1)
    g = (D - S).clamp_min(0.0)
    if float(g) <= 1e-12 * float(S):
        return d < S * (1.0 - 1e-9)
    R = row_norms2.max()
    E = (g * (R ** 3.0)).sqrt()
    ell = torch.maximum(S ** -1.0, lam.min() - E)
    mask_d = d + row_norms2 * 2.0 * (ell ** -3.0) * E < S * ((D / S) ** -1.0) * (1.0 - 1e-9)
    z = g * lam.max()
    alpha = 0.5 * (2.0 + z + (z * (z + 4.0)).sqrt())
    t_k = (FU2 / lam).sum(dim=-1)
    mask_c = (d.sqrt() + (alpha - 1.0) * (lam.min() ** -0.5) * t_k.sqrt()).square() < (S * S / D) * (1.0 - 1e-9)
    return mask_c | mask_d


def _instances() -> list[tuple[str, torch.Tensor]]:
    specs = [("gauss", 2), ("gauss", 3), ("gauss", 5), ("poly", 3), ("poly", 5), ("poly", 6)]
    out = []
    for s, (kind, p) in enumerate(specs):
        g = torch.Generator().manual_seed(s)
        if kind == "gauss":
            F = torch.randn((300, p), generator=g, dtype=torch.float64)
        else:
            x = 2.0 * torch.rand((300,), generator=g, dtype=torch.float64) - 1.0
            F = torch.stack([x ** j for j in range(p)], dim=-1)
        out.append((f"{kind}_p{p}", F))
    return out


def _mult_iterates(F: torch.Tensor, steps: tuple[int, ...]) -> list[torch.Tensor]:
    m = F.shape[0]
    w = torch.full((m,), 1.0 / m, dtype=torch.float64)
    out = [w.clone()]
    done = 0
    for target in steps:
        for _ in range(target - done):
            M = _gram(F, w)
            a = torch.linalg.solve(M, F.T).square().sum(dim=0)
            w = w * a.clamp_min(0.0).sqrt()
            w = w / w.sum()
        out.append(w.clone())
        done = target
    return out


def test_screen_a_301_exact_oracle():
    F = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    w = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)
    assert screen_kiefer(F, w, q=-1.0).tolist() == [False, False, True]


def test_screen_a_301_safety_and_gain():
    strictly_more = False
    for name, F in _instances():
        w_star = approximate_design(F, "A", tol=1e-12)["weights"]
        iterates = _mult_iterates(F, (10, 100, 1000))
        for w in iterates:
            mask = screen_kiefer(F, w, q=-1.0)
            if bool(mask.any()):
                assert float(w_star[mask].max()) <= 1e-9, f"unsafe screen on {name}"
            new_c = int(mask.sum())
            old_c = int(_screen_a_190(F, w).sum())
            assert new_c >= old_c
            if new_c > old_c:
                strictly_more = True
        w_1000 = iterates[-1]
        if name == "poly_p5":
            assert int(screen_kiefer(F, w_1000, q=-1.0).sum()) >= int(_screen_a_190(F, w_1000).sum())
    assert strictly_more
