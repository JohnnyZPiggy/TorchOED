"""Tests for §271 compound run-count rounding and integer front tolerance (#1895)."""
import itertools
import math

import pytest
import torch

from torchoed.solvers.compound import compound_design, integer_front_bound, round_compound_design


def _all_n_run_objectives(F: torch.Tensor, n: int) -> list[tuple[float, float]]:
    m, p = F.shape
    combs = list(itertools.combinations_with_replacement(range(m), n))
    W = torch.zeros((len(combs), m), dtype=torch.float64)
    for r, comb in enumerate(combs):
        for idx in comb:
            W[r, idx] += 1.0 / n
    M = torch.einsum("rm,mi,mj->rij", W, F, F)
    L, info = torch.linalg.cholesky_ex(0.5 * (M + M.mT))
    ok = info == 0
    L = L[ok]
    ell_d = 2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) / p
    ell_a = -torch.cholesky_inverse(L).diagonal(dim1=-2, dim2=-1).sum(dim=-1).log()
    return list(zip(ell_d.tolist(), ell_a.tolist()))


def test_oracle_271e_and_small_n():
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    xi = torch.tensor([5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0], dtype=torch.float64)
    expected = {3: (0.75, -1.4168693728155161), 4: (0.9, -1.3862943611198906),
                5: (0.72, -1.4271476860285148), 8: (0.9, -1.3862943611198906)}
    for n, (rho_ref, val_ref) in expected.items():
        res = round_compound_design(F, xi, n, (0.5, 0.5, 0.0), 0.0)
        assert abs(res["rho"] - rho_ref) <= 1e-12 and abs(res["value"] - val_ref) <= 1e-12
        assert int(res["counts"].sum().item()) == n
    with pytest.raises(ValueError):
        round_compound_design(F, xi, 2, (0.5, 0.5, 0.0), 0.0)


def test_random_enumeration_oracle():
    gen = torch.Generator().manual_seed(18950)
    checked = 0
    while checked < 20:
        p = int(torch.randint(2, 4, (1,), generator=gen).item())
        m = int(torch.randint(p + 1, 7, (1,), generator=gen).item())
        F = torch.randn(m, p, generator=gen, dtype=torch.float64)
        if torch.linalg.matrix_rank(F) < p:
            continue
        ld = float(torch.rand(1, generator=gen, dtype=torch.float64).item())
        sol = compound_design(F, (ld, 1.0 - ld, 0.0), tol=1e-10)
        supp = int((sol["weights"] > 1e-6 * sol["weights"].max()).sum().item())
        if supp > 7:
            continue
        n = int(torch.randint(supp, 8, (1,), generator=gen).item())
        res = round_compound_design(F, sol["weights"], n, (ld, 1.0 - ld, 0.0), float(sol["gap"]))
        best_enum = max(ld * d + (1.0 - ld) * a for d, a in _all_n_run_objectives(F, n))
        assert best_enum <= res["value"] + res["loss"] + 1e-10
        assert res["loss"] <= float(sol["gap"]) - math.log(res["rho"]) + 1e-5
        checked += 1


def test_integer_front_and_enumeration():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    lams = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    sols = [compound_design(F, (float(l), 1.0 - float(l), 0.0), tol=1e-10) for l in lams]
    uppers = torch.tensor([float(l) * float(s["objectives"][0]) + (1.0 - float(l)) * float(s["objectives"][1]) + float(s["gap"])
                           for l, s in zip(lams, sols)], dtype=torch.float64)
    refs, enum_refs = {6: 0.1177830357, 10: 0.0408219946, 20: 0.0296894032}, {6: 0.0840609098, 10: 0.0360032063}
    for n, delta_ref in refs.items():
        objs = torch.stack([round_compound_design(F, s["weights"], n, (float(l), 1.0 - float(l), 0.0), float(s["gap"]))["objectives"][:2]
                            for l, s in zip(lams, sols)])
        fb = integer_front_bound(objs, lams, uppers)
        assert abs(fb["delta"] - delta_ref) <= 1e-7
        if n in enum_refs:
            all_pts = _all_n_run_objectives(F, n)
            for d, a in all_pts:
                assert any(d <= float(p[0]) + fb["delta"] + 1e-11 and a <= float(p[1]) + fb["delta"] + 1e-11 for p in fb["points"])
            best_objs = torch.tensor([max(all_pts, key=lambda t: float(l) * t[0] + (1.0 - float(l)) * t[1]) for l in lams], dtype=torch.float64)
            assert abs(integer_front_bound(best_objs, lams, uppers)["delta"] - enum_refs[n]) <= 1e-7


def test_271c_counterexample():
    objs = torch.tensor([[0.0, 2.0], [2.0, 0.0]], dtype=torch.float64)
    fb = integer_front_bound(objs, torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64), torch.tensor([2.0, 1.0, 2.0], dtype=torch.float64))
    assert abs(fb["delta"] - 1.0) <= 1e-12
    assert any(0.9 <= float(p[0]) + fb["delta"] and 0.9 <= float(p[1]) + fb["delta"] for p in fb["points"])


def test_duplicate_row_merge_271a():
    x = torch.tensor([-1.0, 0.0, 1.0, 1.0], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    xi = torch.tensor([5.0 / 18.0, 4.0 / 9.0, 5.0 / 36.0, 5.0 / 36.0], dtype=torch.float64)
    res = round_compound_design(F, xi, 3, (0.5, 0.5, 0.0), 0.0)
    assert int(res["counts"].sum().item()) == 3
    assert int(res["counts"][2].item()) + int(res["counts"][3].item()) == 1 and int(res["counts"][3].item()) == 0
    assert abs(res["rho"] - 0.75) <= 1e-12
    assert abs(res["value"] - (-1.4168693728155161006204571482311)) <= 1e-12


def test_n_less_than_support_271a():
    from fractions import Fraction
    x = torch.tensor([-1.0, -0.5, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x), dim=1)
    xi = torch.full((4,), 0.25, dtype=torch.float64)
    res = round_compound_design(F, xi, 3, (1.0, 0.0, 0.0), 0.0)
    assert res["counts"].tolist() == [1, 1, 1, 0]
    assert res["rho"] == 0.0
    xs_q = [Fraction(-1), Fraction(-1, 2), Fraction(1, 2)]
    m00 = Fraction(len(xs_q), 3)
    m01 = sum(xs_q) / 3
    m11 = sum(v * v for v in xs_q) / 3
    val_ref = 0.5 * math.log(float(m00 * m11 - m01 * m01))
    assert abs(res["value"] - val_ref) <= 1e-12
