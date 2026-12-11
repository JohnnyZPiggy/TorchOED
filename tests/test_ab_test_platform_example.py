"""Tests for the P10 A/B-test platform example."""
from __future__ import annotations

from fractions import Fraction
import importlib.util
import math
from pathlib import Path
import time

import pytest


def _load_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "ab_test_platform.py"
    spec = importlib.util.spec_from_file_location("ab_test_platform", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _exact_lambda_a1(d: int, x: int) -> Fraction:
    return Fraction(1 << d, (d + 1) * math.comb(d, x))


def test_ab_test_platform_example():
    mod = _load_example()
    t0 = time.perf_counter()
    res = mod.main(seed=0)
    assert time.perf_counter() - t0 < 20.0

    # 1. Plan
    assert res["n_unadjusted"] == 394
    assert res["n_cuped"] < res["n_unadjusted"]

    # 2. Randomization balance per stratum
    strata, assign, bmax = res["strata"], res["assignment"], res["max_block_size"]
    for s in (0, 1, 2):
        a_s = assign[strata == s]
        diff = abs(int((a_s == 1).sum().item()) - int((a_s == 0).sum().item()))
        assert diff <= 1 + bmax / 2

    # 3. CUPED SE < 0.8 * unadjusted pooled SE (recomputed in test)
    y, T = res["y"], res["treatment"]
    y1, y0 = y[T == 1.0], y[T == 0.0]
    n1, n0 = y1.numel(), y0.numel()
    sp2 = float(((y1 - y1.mean()).square().sum() + (y0 - y0.mean()).square().sum()).item()) / (n1 + n0 - 2)
    se_ref = (sp2 * (1.0 / n1 + 1.0 / n0)) ** 0.5
    assert res["unadjusted_se"] == pytest.approx(se_ref, abs=1e-12)
    assert res["cuped_se"] < 0.8 * se_ref

    # 4. Group-sequential monitoring recomputed from y and T
    N = y.numel()
    z_ref = []
    for m in (N // 3, (2 * N) // 3, N):
        ym1, ym0 = y[:m][T[:m] == 1.0], y[:m][T[:m] == 0.0]
        m1, m0 = ym1.numel(), ym0.numel()
        s2 = float(((ym1 - ym1.mean()).square().sum() + (ym0 - ym0.mean()).square().sum()).item()) / (m1 + m0 - 2)
        z_ref.append(float((ym1.mean() - ym0.mean()).item()) / ((s2 * (1.0 / m1 + 1.0 / m0)) ** 0.5))
    for zr, zm in zip(z_ref, res["z_looks"]):
        assert zm == pytest.approx(zr, abs=1e-12)
    stop_ref = next(
        (i for i, (z, c, f) in enumerate(zip(z_ref, res["efficacy_bounds"], res["futility_bounds"]), 1) if z >= c or z < f),
        3,
    )
    assert res["stop_look"] == stop_ref

    # 5. Always-valid exact Fraction full prefix walk
    disc, pos = res["av_discordant"], res["av_positive"]
    lam = _exact_lambda_a1(res["av_D"], res["av_x"])
    assert res["av_reject"] == (lam >= 20)
    if res["av_reject"]:
        for k in range(1, res["av_stop"]):
            assert _exact_lambda_a1(int(disc[k].item()), int(pos[k].item())) < 20
        assert _exact_lambda_a1(int(disc[res["av_stop"]].item()), int(pos[res["av_stop"]].item())) >= 20
    else:
        for k in range(1, len(disc)):
            assert _exact_lambda_a1(int(disc[k].item()), int(pos[k].item())) < 20
