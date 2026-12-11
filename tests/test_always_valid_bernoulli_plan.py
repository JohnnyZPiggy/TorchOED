"""Tests for always_valid_bernoulli_plan (§224)."""

from fractions import Fraction
import itertools

import pytest

from torchoed.always_valid import always_valid_bernoulli_plan


def _exact_reject(d: int, x: int, a: Fraction, thresh: Fraction) -> bool:
    num = Fraction(1 << d)
    for j in range(x):
        num *= a + j
    for j in range(d - x):
        num *= a + j
    den = Fraction(1)
    for j in range(d):
        den *= 2 * a + j
    return num / den >= thresh


def _brute_force_plan(p_t: Fraction, p_c: Fraction, n: int, a: Fraction, alpha: Fraction) -> tuple[Fraction, Fraction]:
    r_pos, r_neg = p_t * (1 - p_c), p_c * (1 - p_t)
    probs = (r_pos, r_neg, 1 - r_pos - r_neg)
    thresh = Fraction(1) / alpha
    rej = {(d, x): _exact_reject(d, x, a, thresh) for d in range(1, n + 1) for x in range(d + 1)}
    p_reject, exp_min = Fraction(0), Fraction(0)
    for path in itertools.product((0, 1, 2), repeat=n):
        prob, d, x, stop, hit = Fraction(1), 0, 0, n, False
        for step, out in enumerate(path, start=1):
            prob *= probs[out]
            if out == 0:
                d, x = d + 1, x + 1
            elif out == 1:
                d += 1
            if not hit and d > 0 and rej[(d, x)]:
                stop, hit = step, True
        if hit:
            p_reject += prob
        exp_min += prob * stop
    return p_reject, exp_min


def test_section_224_oracle():
    r5000 = always_valid_bernoulli_plan(0.12, 0.10, n=5000)
    assert r5000["q"] == pytest.approx(49 / 250, abs=1e-15)
    assert r5000["pi"] == pytest.approx(27 / 49, abs=1e-15)
    assert r5000["power"] == pytest.approx(0.528255363994, abs=1e-11)
    assert always_valid_bernoulli_plan(0.12, 0.10, n=20000)["power"] == pytest.approx(0.998269012430, abs=1e-11)
    r_star = always_valid_bernoulli_plan(0.12, 0.10, power=0.8)
    assert r_star["n"] == 8233 and r_star["power"] == pytest.approx(0.800008884367, abs=1e-11)
    assert always_valid_bernoulli_plan(0.12, 0.10, n=8232)["power"] == pytest.approx(0.799948102604, abs=1e-11)

    r2 = always_valid_bernoulli_plan(0.6, 0.5, power=0.8)
    assert r2["n"] == 752 and r2["power"] == pytest.approx(0.800298354242, abs=1e-11)
    assert always_valid_bernoulli_plan(0.6, 0.5, n=751)["power"] == pytest.approx(0.799666244725, abs=1e-11)
    assert (1.0 - always_valid_bernoulli_plan(0.6, 0.5, n=5000)["power"]) == pytest.approx(2.1937e-11, rel=1e-3)
    assert always_valid_bernoulli_plan(0.6, 0.5, n=1500)["expected_pairs"] == pytest.approx(480.106, abs=1e-3)


def test_exact_fraction_oracle():
    for p_t, p_c in ((Fraction(1, 2), Fraction(1, 4)), (Fraction(3, 10), Fraction(7, 10)), (Fraction(9, 10), Fraction(1, 10))):
        for a in (Fraction(1, 2), Fraction(1), Fraction(3)):
            for alpha in (Fraction(1, 4), Fraction(1, 20)):
                for n in (0, 5, 7):
                    p_ref, e_ref = _brute_force_plan(p_t, p_c, n, a, alpha)
                    res = always_valid_bernoulli_plan(float(p_t), float(p_c), n=n, a=float(a), alpha=float(alpha))
                    assert res["power"] == pytest.approx(float(p_ref), abs=1e-13)
                    assert res["expected_pairs"] == pytest.approx(float(e_ref), abs=1e-13)
    r_pos, r_neg = 0.6 * 0.7, 0.3 * 0.4
    assert always_valid_bernoulli_plan(0.6, 0.3, n=7)["power"] == pytest.approx(0.0, abs=1e-13)
    assert always_valid_bernoulli_plan(0.6, 0.3, n=8)["power"] == pytest.approx(r_pos**8 + r_neg**8, abs=1e-13)


def test_monotonicity_and_edge_cases():
    prev = -1.0
    for n in range(0, 401, 5):
        p = always_valid_bernoulli_plan(0.3, 0.2, n=n)["power"]
        assert p >= prev - 1e-15
        prev = p
    assert always_valid_bernoulli_plan(0.4, 0.4, n=2000)["power"] <= 0.05 + 1e-15
    with pytest.raises(ValueError, match="pi = 1/2"):
        always_valid_bernoulli_plan(0.4, 0.4, power=0.8)
    r0 = always_valid_bernoulli_plan(0.0, 0.0, n=100)
    assert r0["power"] == 0.0 and r0["expected_pairs"] == 100.0
    with pytest.raises(ValueError, match="q = 0"):
        always_valid_bernoulli_plan(0.0, 0.0, power=0.8)
    for kwargs in ({}, {"n": 10, "power": 0.8}, {"n": -1}, {"power": 1.0}, {"n": 10, "a": 0.0}, {"n": 10, "alpha": 0.0}):
        with pytest.raises(ValueError):
            always_valid_bernoulli_plan(0.5, 0.4, **kwargs)
