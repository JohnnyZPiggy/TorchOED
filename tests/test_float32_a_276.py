"""Tests for P11 gate §276 float32 A sensitivities and multiplicative A search (#1919)."""
import pytest
import torch

from torchoed import approximate_design
from torchoed.operators.information import _sensitivities_f32_a


def test_oracle_276_e():
    np = pytest.importorskip("numpy")
    F0 = torch.from_numpy(np.random.default_rng(0).standard_normal((10_000, 10)))
    scales = [torch.ones(10, dtype=torch.float64), torch.logspace(0.0, 1.0, 10, dtype=torch.float64), torch.logspace(0.0, 3.0, 10, dtype=torch.float64)]
    coeffs = [_sensitivities_f32_a(F0 * s, ((F0 * s).mT @ (F0 * s)) / 10_000)["coefficient"] for s in scales]
    assert coeffs[0] == pytest.approx(2.8131e-5, rel=1e-2)
    assert coeffs[1] == pytest.approx(4.2904e-4, rel=1e-2)
    assert coeffs[2] > 1.0


def test_independent_oracle_276_bounds():
    g = torch.Generator().manual_seed(276)
    for _ in range(40):
        p = int(torch.randint(2, 9, (1,), generator=g))
        m = int(torch.randint(p + 2, 201, (1,), generator=g))
        F = torch.randn((m, p), generator=g, dtype=torch.float64) * torch.pow(10.0, torch.rand(p, generator=g, dtype=torch.float64))
        w = torch.rand(m, generator=g, dtype=torch.float64)
        w = w / w.sum()
        M = F.mT @ (w[:, None] * F)
        out = _sensitivities_f32_a(F, M)
        a_ref = torch.linalg.solve(M, F.mT).square().sum(0)
        assert torch.all((a_ref - out["a"]).abs() <= out["coefficient"] * out["a"] + 1e-12 * a_ref)
        tr_ref = float(torch.linalg.inv(M).trace())
        assert out["trace_lower"] <= tr_ref <= out["trace_upper"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_approximate_design_a_float32_matches_float64(seed):
    g = torch.Generator().manual_seed(1919 + seed)
    F = torch.randn((2_000, 6), generator=g, dtype=torch.float64)
    r64 = approximate_design(F, "A", method="multiplicative", gram="float64", tol=1e-6)
    r32 = approximate_design(F, "A", method="multiplicative", gram="float32", tol=1e-6)
    assert float(r32["value"]) == pytest.approx(float(r64["value"]), rel=1e-6)
    assert r32["efficiency_bound"] >= 1.0 - 1e-6


def test_d_unchanged_and_unsupported_float32_combinations():
    g = torch.Generator().manual_seed(42)
    F = torch.randn((200, 4), generator=g, dtype=torch.float64)
    r64 = approximate_design(F, "D", method="multiplicative", gram="float64", tol=1e-6)
    r32 = approximate_design(F, "D", method="multiplicative", gram="float32", tol=1e-6)
    assert float(r32["value"]) == pytest.approx(float(r64["value"]), rel=1e-6)
    assert r32["efficiency_bound"] >= 1.0 - 1e-6
    B = torch.eye(4, dtype=torch.float64)
    with pytest.raises(ValueError):
        approximate_design(F, "I", B=B, method="multiplicative", gram="float32")
    with pytest.raises(ValueError):
        approximate_design(F, "A", method="away", gram="float32")
