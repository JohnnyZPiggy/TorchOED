"""Tests for §304 certified lazy A-sensitivity scan in pairwise Frank–Wolfe (#2131)."""

import pytest
import torch

from torchoed import approximate_design
from torchoed.solvers import frank_wolfe as fw


def _make_gaussian(m: int = 4_000, p: int = 5, seed: int = 3040) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, p, generator=g, dtype=torch.float64)


def _make_poly_asym(m: int = 4_000) -> torch.Tensor:
    x = torch.linspace(-1.0, 1.3, m, dtype=torch.float64)
    return torch.stack([x**k for k in range(5)], dim=1)


def test_rho_a_rational_oracle():
    M = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64))
    N = torch.diag(torch.tensor([1.5, 1.5], dtype=torch.float64))
    assert abs(fw._rho_a(M, N) - 16.0 / 9.0) < 1e-15


def test_rho_a_bound_oracle():
    g = torch.Generator().manual_seed(3041)
    for p in (2, 5):
        for _ in range(25):
            A = torch.randn(p, p, generator=g, dtype=torch.float64)
            M = A.mT @ A + 0.5 * torch.eye(p, dtype=torch.float64)
            fj = torch.randn(p, generator=g, dtype=torch.float64)
            fl = torch.randn(p, generator=g, dtype=torch.float64)
            lmin = float(torch.linalg.eigvalsh(M)[0])
            alpha = 0.25 * lmin / float(fl.square().sum() + 1.0)
            N = M + alpha * (torch.outer(fj, fj) - torch.outer(fl, fl))
            rho = fw._rho_a(M, N)
            Minv = torch.linalg.inv(M)
            Ninv = torch.linalg.inv(N)
            F = torch.randn(20, p, generator=g, dtype=torch.float64)
            a_m = (F @ Minv.mT).square().sum(1)
            a_n = (F @ Ninv.mT).square().sum(1)
            assert bool((a_n <= rho * a_m * (1.0 + 1e-12)).all())


@pytest.mark.parametrize("name,F", [("gaussian", _make_gaussian()), ("poly_asym", _make_poly_asym())])
def test_lazy_a_shared_trajectory_selection(name, F, monkeypatch):
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 10**12)
    p = F.shape[1]
    C = torch.eye(p, dtype=F.dtype)
    w = fw._init_fw_weights(F, None)
    keys, R_scale, M_prev = None, 1.0, None
    skipped_any = False
    for _ in range(60):
        support = (w > 0).nonzero().flatten()
        X = F[support]
        M = X.mT @ (w[support, None] * X)
        L = torch.linalg.cholesky(M)
        V = torch.linalg.solve_triangular(L, C, upper=False)
        W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
        Gt = W @ V
        s = Gt.square().sum(1)
        a_ref = int(s.argmax())
        b_ref = int(support[s[support].argmin()])

        a_laz, b_laz, _, _, keys, R_scale, did_full, n_eval = fw._lazy_a_scan(
            F, L, V, support, keys, R_scale, M_prev, M,
        )
        M_prev = M
        if not did_full and n_eval < F.shape[0]:
            skipped_any = True

        if a_laz != a_ref:
            assert abs(float(s[a_laz]) - float(s[a_ref])) <= 1e-12 * abs(float(s[a_ref]))
        if b_laz != b_ref:
            assert abs(float(s[b_laz]) - float(s[b_ref])) <= 1e-12 * abs(float(s[b_ref]))

        # Advance along the reference trajectory.
        d = W.square().sum(1)
        da, db, dab = d[a_ref], d[b_ref], W[a_ref] @ W[b_ref]
        e1, e2 = da - db, (da * db - dab.square()).clamp_min(0)
        q = s[b_ref] - s[a_ref]
        c2 = s[a_ref] * db + s[b_ref] * da - 2 * (Gt[a_ref] @ Gt[b_ref]) * dab
        disc = c2.square() - (c2 * e1 + q * e2) * q
        denom = c2 + disc.clamp_min(0).sqrt()
        root = float(-q / denom) if disc >= 0 and denom > 0 else float("inf")
        alpha = min(root, float(w[b_ref]))
        w[a_ref] += alpha
        w[b_ref] -= alpha
    assert skipped_any


@pytest.mark.parametrize(
    "name,F,tol",
    [
        ("gaussian", _make_gaussian(4_000, 5, 3040), 1e-6),
        ("poly_asym", _make_poly_asym(1_000), 1e-5),
    ],
)
def test_lazy_a_end_to_end(name, F, tol, monkeypatch):
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 10**12)
    ref = approximate_design(F, "A", method="pairwise", tol=tol)
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 0)
    laz = approximate_design(F, "A", method="pairwise", tol=tol)
    assert ref["efficiency_bound"] >= 1.0 - tol
    assert laz["efficiency_bound"] >= 1.0 - tol
    assert abs(laz["value"] - ref["value"]) <= 1.1 * tol * abs(ref["value"])
