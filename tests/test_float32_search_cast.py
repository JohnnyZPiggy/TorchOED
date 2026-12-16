"""Tests for float32 cast-once search and float32 multiplicative D (#1944)."""
import math
import pytest
import torch

from torchoed import approximate_design
from torchoed.operators.information import _gram_float32, _sensitivities_f32_a, _sensitivities_f32_apriori
from torchoed.solvers.frank_wolfe import _away_float32, _exact_step, _init_fw_weights
from torchoed.solvers.multiplicative import _multiplicative_float32_a, _multiplicative_weights


def _old_mult_a(F, tol, max_iter):
    w, best, stale, used = _multiplicative_weights(F, None), 0.0, 0, 0
    for _ in range(max_iter):
        gram, _ = _gram_float32(F, w, chunk=4096)
        sens = _sensitivities_f32_a(F, gram)
        bound = sens["efficiency_lower"]
        if not (sens["coefficient"] < float("inf")) or bound >= 1.0 - max(tol, 1e-5):
            break
        best, stale = (bound, 0) if bound >= best + 1e-12 else (best, stale + 1)
        if stale == 20:
            break
        v = w * sens["a"].clamp_min(0).sqrt()
        w, used = v / v.sum(), used + 1
    return w, used


def _old_away_d(F, tol, max_iter):
    p, w, target, best, stall, used = F.shape[1], _init_fw_weights(F, None), 1.0 - max(tol, 1e-6), -float("inf"), 0, 0
    while used < max_iter:
        M_hat, _ = _gram_float32(F, w, chunk=4096)
        sens = _sensitivities_f32_apriori(F, M_hat)
        eff = float(sens["efficiency_lower"])
        best, stall = (eff, 0) if eff >= best + 1e-12 else (best, stall + 1)
        if eff >= target or stall >= 20:
            break
        d, sup = sens["d"], (w > 0).nonzero().flatten()
        a, b = torch.stack((d.argmax(), sup[d[sup].argmin()])).tolist()
        away = len(sup) > 1 and bool(p - d[b] > d[a] - p)
        k = b if away else a
        lo, hi = (-float(w[k] / (1.0 - w[k])), 0.0) if away else (0.0, 1.0)
        t = _exact_step("D", float(d[k]), float(d[k]), float(p), p, lo, hi)
        w *= 1.0 - t
        w[k] = 0.0 if (away and t == lo) else w[k] + t
        used += 1
    return w / w.sum(), used


def test_cast_once_bit_identical():
    g = torch.Generator().manual_seed(1944)
    F = torch.randn((3000, 6), dtype=torch.float64, generator=g)
    w_a, it_a = _multiplicative_float32_a(F, 1e-6, 500, None)
    w_a_old, it_a_old = _old_mult_a(F, 1e-6, 500)
    assert torch.equal(w_a, w_a_old) and it_a == it_a_old
    r_a = approximate_design(F, "A", method="multiplicative", gram="float32", tol=1e-6, max_iter=500)
    r_a_ref = approximate_design(F, "A", method="multiplicative", gram="float64", tol=1e-6, max_iter=500 - it_a_old, initial_weights=w_a_old)
    assert torch.equal(r_a["weights"], r_a_ref["weights"]) and r_a["iterations"] == r_a_ref["iterations"] + it_a_old

    w_d, it_d = _away_float32(F, 1e-6, 500, None)
    w_d_old, it_d_old = _old_away_d(F, 1e-6, 500)
    assert torch.equal(w_d, w_d_old) and it_d == it_d_old
    r_d = approximate_design(F, "D", method="away", gram="float32", tol=1e-6, max_iter=500)
    r_d_ref = approximate_design(F, "D", method="away", gram="float64", tol=1e-6, max_iter=500 - it_d_old, initial_weights=w_d_old)
    assert torch.equal(r_d["weights"], r_d_ref["weights"]) and r_d["iterations"] == r_d_ref["iterations"] + it_d_old


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_multiplicative_d_float32_oracle(seed):
    g = torch.Generator().manual_seed(seed)
    F = torch.randn((2000, 5), dtype=torch.float64, generator=g)
    r32 = approximate_design(F, "D", method="multiplicative", gram="float32", tol=1e-6)
    r64 = approximate_design(F, "D", method="multiplicative", gram="float64", tol=1e-10)
    M32 = F.mT @ (r32["weights"][:, None] * F)
    M64 = F.mT @ (r64["weights"][:, None] * F)
    eff = math.exp(float(torch.linalg.slogdet(M32).logabsdet - torch.linalg.slogdet(M64).logabsdet) / 5)
    assert eff >= 1.0 - 1e-5
