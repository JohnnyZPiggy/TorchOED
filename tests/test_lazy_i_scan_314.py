import pytest
import torch

from torchoed import approximate_design
from torchoed.solvers import frank_wolfe as fw


def _rho_i_oracle(M_prev: torch.Tensor, M: torch.Tensor, C: torch.Tensor) -> float:
    D = torch.linalg.solve(M, M_prev)
    T = torch.linalg.solve_triangular(C, D.mT @ C, upper=False).mT
    return float(torch.linalg.svdvals(T)[0].square())


def test_rho_i_hand_example_and_matches_rho_a():
    M = torch.diag(torch.tensor([2.0, 2.0], dtype=torch.float64))
    N = torch.diag(torch.tensor([3.0, 1.0], dtype=torch.float64))
    f_j = torch.tensor([1.0, 0.0], dtype=torch.float64)
    f_l = torch.tensor([0.0, 1.0], dtype=torch.float64)
    C = torch.linalg.cholesky(torch.diag(torch.tensor([4.0, 9.0], dtype=torch.float64)))
    assert abs(fw._rho_i(M, N, f_j, f_l, 1.0, C) - 4.0) <= 1e-14

    gen = torch.Generator().manual_seed(3140)
    for _ in range(20):
        p = int(torch.randint(2, 7, (1,), generator=gen))
        A = torch.randn((p, p), generator=gen, dtype=torch.float64)
        f1 = torch.randn(p, generator=gen, dtype=torch.float64)
        f2 = torch.randn(p, generator=gen, dtype=torch.float64)
        alpha = float(torch.rand(1, generator=gen, dtype=torch.float64) * 0.2)
        M0 = A @ A.mT + torch.eye(p, dtype=torch.float64) + alpha * torch.outer(f2, f2)
        N0 = M0 + alpha * (torch.outer(f1, f1) - torch.outer(f2, f2))
        Eye = torch.eye(p, dtype=torch.float64)
        ra = fw._rho_a(M0, N0)
        ri = fw._rho_i(M0, N0, f1, f2, alpha, Eye)
        assert ri == pytest.approx(ra, rel=1e-12)


def test_rho_i_compression_oracle():
    gen = torch.Generator().manual_seed(3141)
    for k in range(60):
        p = (1, 2, 5, 10)[k % 4]
        A = torch.randn((p, p), generator=gen, dtype=torch.float64)
        Bc = torch.randn((p, p), generator=gen, dtype=torch.float64)
        C = torch.linalg.cholesky(Bc @ Bc.mT + 0.5 * torch.eye(p, dtype=torch.float64))
        f1 = torch.randn(p, generator=gen, dtype=torch.float64)
        if k % 6 == 0:
            f2 = f1.clone()
        elif k % 6 == 1:
            f2 = -1.7 * f1
        else:
            f2 = torch.randn(p, generator=gen, dtype=torch.float64)
        alpha = 0.0 if k % 5 == 0 else float(torch.rand(1, generator=gen, dtype=torch.float64) * 0.15)
        M0 = A @ A.mT + torch.eye(p, dtype=torch.float64) + alpha * torch.outer(f2, f2)
        N0 = M0 + alpha * (torch.outer(f1, f1) - torch.outer(f2, f2))
        got = fw._rho_i(M0, N0, f1, f2, alpha, C)
        exp = _rho_i_oracle(M0, N0, C)
        assert got == pytest.approx(exp, rel=1e-10)


def test_lazy_i_selection_identity_and_certification(monkeypatch):
    gen = torch.Generator().manual_seed(3142)
    m, p = 20_000, 5
    F = torch.randn((m, p), generator=gen, dtype=torch.float64)
    Bc = torch.randn((p, p), generator=gen, dtype=torch.float64)
    B = Bc @ Bc.mT + torch.eye(p, dtype=torch.float64)
    tol = 1e-6

    monkeypatch.setattr(fw, "_LAZY_MIN_M", 10**12)
    ref = approximate_design(F, "I", B=B, method="pairwise", tol=tol)

    orig_scan = fw._lazy_i_scan
    calls = {"n": 0, "skipped": 0}

    def spy_scan(F_, L_, C_, V_, support_, keys_, R_scale_, M_prev_, M_, step_info_):
        out = orig_scan(F_, L_, C_, V_, support_, keys_, R_scale_, M_prev_, M_, step_info_)
        a, b, _, _, _, _, did_full, n_eval = out
        calls["n"] += 1
        calls["skipped"] += (F_.shape[0] - n_eval)
        if not did_full:
            W_ = torch.linalg.solve_triangular(L_.mT, F_, upper=True, left=False)
            s_full = (W_ @ V_).square().sum(1)
            assert a == int(s_full.argmax())
            assert b == int(support_[s_full[support_].argmin()])
        return out

    monkeypatch.setattr(fw, "_LAZY_MIN_M", 0)
    monkeypatch.setattr(fw, "_lazy_i_scan", spy_scan)
    lazy = approximate_design(F, "I", B=B, method="pairwise", tol=tol)

    assert calls["n"] > 0 and calls["skipped"] > 0
    assert ref["efficiency_bound"] >= 1.0 - tol
    assert lazy["efficiency_bound"] >= 1.0 - tol
    rel_diff = abs(lazy["value"] - ref["value"]) / abs(ref["value"])
    assert rel_diff <= 1.1 * tol


def test_lazy_i_reanchor_matches_non_lazy(monkeypatch):
    # Check both certification and value agreement within tol across platforms
    # (different BLAS/randn streams can stop at nearby iterates with dw ~ sqrt(tol)).
    gen = torch.Generator().manual_seed(3142)
    F = torch.randn((5_000, 5), generator=gen, dtype=torch.float64)
    Bc = torch.randn((5, 5), generator=gen, dtype=torch.float64)
    B = Bc @ Bc.mT + torch.eye(5, dtype=torch.float64)
    tol = 1e-6
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 10**12)
    ref = approximate_design(F, "I", B=B, method="pairwise", tol=tol)
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 0)
    lazy = approximate_design(F, "I", B=B, method="pairwise", tol=tol)
    assert ref["efficiency_bound"] >= 1.0 - tol
    assert lazy["efficiency_bound"] >= 1.0 - tol
    assert abs(lazy["value"] - ref["value"]) / abs(ref["value"]) <= 1.1 * tol
    assert abs(lazy["efficiency_bound"] - ref["efficiency_bound"]) <= 1.1 * tol
