"""Tests for active-set local I solves in _maximin_locals (#2326)."""
import torch

import torchoed.solvers.maximin as mm
from torchoed import approximate_design, maximin_design


def _s1_small():
    x = torch.linspace(0.0, 1.0, 3001, dtype=torch.float64)
    rates = torch.linspace(1.0, 5.0, 6, dtype=torch.float64)
    e = torch.exp(-rates[:, None] * x[None, :])
    F = torch.stack([e, -x[None, :] * e], dim=-1)
    B = torch.eye(2, dtype=torch.float64).repeat(6, 1, 1)
    B[:, 0, 0] += 0.5
    return F, B


def test_active_i_locals_oracle_and_maximin(monkeypatch):
    F, B = _s1_small()
    tol = 1e-6
    sub_calls = 0
    orig_ad = mm.approximate_design

    def spy_ad(X, *a, **kw):
        nonlocal sub_calls
        if X.shape[0] < F.shape[1]:
            sub_calls += 1
        return orig_ad(X, *a, **kw)

    monkeypatch.setattr(mm, "approximate_design", spy_ad)
    local, bounds = mm._maximin_locals(F, "I", B, tol, 100_000)
    assert sub_calls >= 1
    assert bool((bounds >= 1.0 - tol).all())

    monkeypatch.setattr(mm, "approximate_design", orig_ad)
    for j in range(F.shape[0]):
        ref = orig_ad(F[j], "I", B=B[j], tol=1e-10, max_iter=100_000)
        v_star = -float(ref["value"])
        assert abs(float(local[j]) - v_star) <= 2e-6 * abs(v_star)

    res_active = maximin_design(F, "I", B=B, method="interior", screen=True)
    assert res_active["reason"] == "certified"

    monkeypatch.setattr(mm, "_ACTIVE_I_MIN_M", F.shape[1])
    res_cold = maximin_design(F, "I", B=B, method="interior", screen=True)
    assert res_cold["reason"] == "certified"
    assert abs(float(res_active["ratio_bound_certified"]) - float(res_cold["ratio_bound_certified"])) <= 1e-6


def test_active_i_locals_seeded_first_subsolve(monkeypatch):
    F, B = _s1_small()
    m, tol, orig_ad = F.shape[1], 1e-6, mm.approximate_design
    prev_supp, first_rows, expect_first = [], [], False

    def spy_ad(X, *a, **kw):
        nonlocal expect_first
        res = orig_ad(X, *a, **kw)
        max_it = kw.get("max_iter", a[4] if len(a) > 4 else 100_000)
        if X.shape[0] < m:
            if expect_first:
                first_rows.append(X.shape[0]); expect_first = False
        elif max_it > 0 or res["efficiency_bound"] >= 1.0 - tol:
            prev_supp.append(int((res["weights"] > 0).sum())); expect_first = True
        return res

    monkeypatch.setattr(mm, "approximate_design", spy_ad)
    _, bounds = mm._maximin_locals(F, "I", B, tol, 100_000)
    assert bool((bounds >= 1.0 - tol).all())
    assert len(first_rows) == F.shape[0] - 1
    assert first_rows == [min(s + max(3 * s, 256), m) for s in prev_supp[:-1]]
