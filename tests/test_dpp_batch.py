"""Tests for dpp_batch (§222, docs/P10_GATE.md)."""

import itertools
import math
import time

import pytest
import torch

from torchoed.selection import dpp_batch


def _chi2_pvalue(obs: list[int], exp: list[float]) -> float:
    o_pool, e_pool, cur_o, cur_e = [], [], 0.0, 0.0
    for oi, ei in zip(obs, exp, strict=True):
        cur_o, cur_e = cur_o + oi, cur_e + ei
        if cur_e >= 5.0:
            o_pool.append(cur_o)
            e_pool.append(cur_e)
            cur_o = cur_e = 0.0
    if cur_e > 0.0:
        o_pool[-1], e_pool[-1] = o_pool[-1] + cur_o, e_pool[-1] + cur_e
    stat = sum((o - e) ** 2 / e for o, e in zip(o_pool, e_pool, strict=True))
    return float(torch.special.gammaincc(torch.tensor(0.5 * (len(o_pool) - 1), dtype=torch.float64), torch.tensor(0.5 * stat, dtype=torch.float64)).item())


def test_dpp_batch_oracle_222f() -> None:
    X = torch.tensor([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=torch.float64)
    res_map = dpp_batch(X, 2, mode="map")
    assert res_map["indices"].tolist() == [2, 3] and abs(float(res_map["log_det"]) - math.log(3.0)) <= 1e-12
    pairs, exact_p = list(itertools.combinations(range(5), 2)), [w / 18.0 for w in (1, 1, 2, 1, 1, 1, 2, 3, 3, 3)]
    n_draws, g = 20_000, torch.Generator().manual_seed(22201)
    counts, incl = {p: 0 for p in pairs}, [0] * 5
    for _ in range(n_draws):
        idx = dpp_batch(X, 2, mode="sample", generator=g)["indices"].tolist()
        counts[tuple(sorted(idx))] += 1
        for i in idx:
            incl[i] += 1
    assert _chi2_pvalue([counts[p] for p in pairs], [n_draws * p for p in exact_p]) > 1e-3
    for i, p_true in enumerate((5 / 18, 5 / 18, 4 / 9, 0.5, 0.5)):
        assert abs(incl[i] / n_draws - p_true) <= 4.0 * math.sqrt(p_true * (1.0 - p_true) / n_draws)
    g2, cond_counts, given = torch.Generator().manual_seed(22202), {r: 0 for r in range(1, 5)}, torch.tensor([0], dtype=torch.int64)
    n_cond = 5_000
    for _ in range(n_cond):
        idx = dpp_batch(X, 1, mode="sample", given=given, generator=g2)["indices"].tolist()
        assert idx[0] != 0
        cond_counts[idx[0]] += 1
    for r, p_true in zip(range(1, 5), (0.2, 0.2, 0.4, 0.2), strict=True):
        assert abs(cond_counts[r] / n_cond - p_true) <= 4.0 * math.sqrt(p_true * (1.0 - p_true) / n_cond)


def test_dpp_batch_exact_enumeration() -> None:
    g_inst = torch.Generator().manual_seed(22203)
    for inst in range(10):
        m, d = 5 + (inst % 4), 2 + (inst % 3)
        k = 1 + (inst % d)
        X = torch.randn((m, d), dtype=torch.float64, generator=g_inst)
        subsets = list(itertools.combinations(range(m), k))
        dets = [float(torch.linalg.det(X[list(s)] @ X[list(s)].T).item()) for s in subsets]
        total, g_s, counts = sum(dets), torch.Generator().manual_seed(3000 + inst), {s: 0 for s in subsets}
        for _ in range(5_000):
            counts[tuple(sorted(dpp_batch(X, k, mode="sample", generator=g_s)["indices"].tolist()))] += 1
        assert _chi2_pvalue([counts[s] for s in subsets], [5_000 * dv / total for dv in dets]) > 1e-4
        res = dpp_batch(X, k, mode="map")
        sel = res["indices"].tolist()
        exact_ld, log_opt = math.log(float(torch.linalg.det(X[sel] @ X[sel].T).item())), math.log(max(dets))
        assert abs(float(res["log_det"]) - exact_ld) <= 1e-10
        assert float(res["log_det"]) <= log_opt + 1e-12 <= float(res["log_upper"]) + 2e-12
        assert log_opt - float(res["log_det"]) <= k * math.log(k) + 1e-12


def test_dpp_batch_scale_smoke() -> None:
    g = torch.Generator().manual_seed(22204)
    X = torch.randn((100_000, 64), dtype=torch.float64, generator=g)
    t0 = time.perf_counter()
    rs, rm = dpp_batch(X, 32, mode="sample", generator=g), dpp_batch(X, 32, mode="map")
    assert time.perf_counter() - t0 < 10.0
    assert int(torch.unique(rs["indices"]).numel()) == 32 and int(torch.unique(rm["indices"]).numel()) == 32
    assert math.isfinite(float(rm["log_gap"])) and float(rm["log_gap"]) >= -1e-12


def test_dpp_batch_errors() -> None:
    X = torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    for bad in (lambda: dpp_batch(X, 3), lambda: dpp_batch(X, 1, given=torch.tensor([0, 1], dtype=torch.int64)), lambda: dpp_batch(torch.ones((2, 2, 2), dtype=torch.float64), 1)):
        with pytest.raises(ValueError):
            bad()
