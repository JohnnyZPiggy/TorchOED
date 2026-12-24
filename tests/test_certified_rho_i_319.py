import math

import pytest
import torch

from torchoed import approximate_design
from torchoed.certificates.robust import _certified_b_metric, _certified_rho_i
from torchoed.solvers import frank_wolfe as fw


def _rho_i_oracle(M_prev: torch.Tensor, M: torch.Tensor, B: torch.Tensor) -> float:
    C = torch.linalg.cholesky(B)
    D = torch.linalg.solve(M, M_prev)
    T = torch.linalg.solve_triangular(C, D.mT @ C, upper=False).mT
    return float(torch.linalg.svdvals(T)[0].square())


def _rand_spd(gen: torch.Generator, p: int, cond: float) -> torch.Tensor:
    Q, _ = torch.linalg.qr(torch.randn((p, p), generator=gen, dtype=torch.float64))
    eigs = torch.logspace(0.0, math.log10(cond), p, dtype=torch.float64)
    A = (Q * eigs) @ Q.mT
    return 0.5 * (A + A.mT)


def test_certified_rho_i_exact_319f():
    B = torch.diag(torch.tensor([4.0, 9.0], dtype=torch.float64))
    M = torch.eye(2, dtype=torch.float64)
    M_prev = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    oracle = (385.0 / 36.0 + math.sqrt((385.0 / 36.0) ** 2 - 36.0)) / 2.0
    metric = _certified_b_metric(B)
    assert metric is not None
    rho_bar = _certified_rho_i(M_prev, M, B, metric[0], metric[1])
    assert oracle <= rho_bar <= oracle * (1.0 + 1e-6)


def test_certified_rho_i_random_cases():
    gen = torch.Generator().manual_seed(3190)
    checked = 0
    for p in (2, 5, 10):
        for cond_m in (10.0, 1e4):
            for cond_b in (1.0, 1e2):
                for alpha in (1e-3, 1e-1):
                    for rep in range(3 if (p, cond_m) != (10, 1e4) else 1):
                        if checked >= 60:
                            break
                        M = _rand_spd(gen, p, cond_m)
                        B = _rand_spd(gen, p, cond_b)
                        f_j = torch.randn(p, generator=gen, dtype=torch.float64)
                        f_l = torch.randn(p, generator=gen, dtype=torch.float64)
                        M_prev = M - alpha * (torch.outer(f_j, f_j) - torch.outer(f_l, f_l))
                        if float(torch.linalg.eigvalsh(M_prev)[0]) <= 0.0:
                            continue
                        metric = _certified_b_metric(B)
                        assert metric is not None
                        rho_bar = _certified_rho_i(M_prev, M, B, metric[0], metric[1])
                        rho = _rho_i_oracle(M_prev, M, B)
                        assert rho_bar >= rho * (1.0 - 1e-12)
                        if cond_m * cond_b <= 1e4:
                            assert rho_bar <= rho * (1.0 + 1e-4)
                        checked += 1
    assert checked >= 48


def test_certified_rho_i_fail_closed():
    B = torch.diag(torch.tensor([1.0, 4.0], dtype=torch.float64))
    metric = _certified_b_metric(B)
    assert metric is not None
    M_indef = torch.diag(torch.tensor([1.0, -0.5], dtype=torch.float64))
    M_prev = torch.eye(2, dtype=torch.float64)
    assert math.isinf(_certified_rho_i(M_prev, M_indef, B, metric[0], metric[1]))
    B_bad = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    assert _certified_b_metric(B_bad) is None
    B_neg = torch.diag(torch.tensor([1.0, -1.0], dtype=torch.float64))
    assert _certified_b_metric(B_neg) is None


def test_lazy_i_certified_end_to_end(monkeypatch):
    gen = torch.Generator().manual_seed(3142)
    m, p, tol = 20_000, 5, 1e-6
    F = torch.randn((m, p), generator=gen, dtype=torch.float64)
    Bc = torch.randn((p, p), generator=gen, dtype=torch.float64)
    B = Bc @ Bc.mT + torch.eye(p, dtype=torch.float64)
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 10**12)
    ref = approximate_design(F, "I", B=B, method="pairwise", tol=tol)
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 0)
    lazy = approximate_design(F, "I", B=B, method="pairwise", tol=tol)
    assert lazy["efficiency_bound"] >= 1.0 - tol
    assert abs(lazy["value"] - ref["value"]) / abs(ref["value"]) <= 1.1 * tol
