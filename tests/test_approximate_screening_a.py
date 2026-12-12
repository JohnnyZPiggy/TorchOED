"""Tests for A-criterion screening (§190 q=-1) and adaptive screening interval (#1541)."""

from unittest.mock import patch

import torch

import torchoed.solvers.approximate as approx_mod
import torchoed.solvers.multiplicative as mult_mod
from torchoed.certificates.screening import screen_d, screen_kiefer
from torchoed.solvers.approximate import approximate_design


def test_a_screening_oracle_190d() -> None:
    xs = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack([torch.ones_like(xs), xs, xs * xs], dim=1)
    removed = 0

    def _wrap(F_act: torch.Tensor, w_act: torch.Tensor, *, q: float = -1.0) -> torch.Tensor:
        nonlocal removed
        m = screen_kiefer(F_act, w_act, q=q)
        removed += int(m.sum().item())
        return m

    with patch.object(mult_mod, "screen_kiefer", side_effect=_wrap):
        res = approximate_design(F, "A", method="multiplicative", screen_every=1, tol=1e-9)
    expected = torch.tensor([0.25, 0.0, 0.5, 0.0, 0.25], dtype=torch.float64)
    assert torch.allclose(res["weights"], expected, atol=1e-6, rtol=0.0)
    assert float(res["weights"][1]) == 0.0 and float(res["weights"][3]) == 0.0
    assert removed == 2


def test_a_screened_matches_unscreened() -> None:
    m = 20_000
    for seed in (15410, 15411, 15412):
        F = torch.randn((m, 6), dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        r0 = approximate_design(F, "A", method="away", screen_every=0, tol=1e-8)
        v0 = float(r0["value"])
        assert float(r0["efficiency_bound"]) >= 1.0 - 1e-8
        for method in ("multiplicative", "away"):
            removed = 0

            def _wrap(F_act: torch.Tensor, w_act: torch.Tensor, *, q: float = -1.0) -> torch.Tensor:
                nonlocal removed
                mask = screen_kiefer(F_act, w_act, q=q)
                removed += int(mask.sum().item())
                return mask

            target_mod = mult_mod if method == "multiplicative" else approx_mod
            with patch.object(target_mod, "screen_kiefer", side_effect=_wrap):
                r1 = approximate_design(F, "A", method=method, screen_every=10, tol=1e-8)
            v1 = float(r1["value"])
            assert abs(v1 - v0) <= 1e-8 * max(1.0, abs(v0))
            assert float(r1["efficiency_bound"]) >= 1.0 - 1e-8
            assert removed >= int(0.9 * m)


def test_adaptive_screening_interval_fewer_passes() -> None:
    F = torch.randn((20_000, 6), dtype=torch.float64, generator=torch.Generator().manual_seed(15410))
    r0 = approximate_design(F, "D", method="away", screen_every=0, tol=1e-8)
    with patch.object(approx_mod, "screen_d", wraps=screen_d) as spy:
        r1 = approximate_design(F, "D", method="away", screen_every=10, tol=1e-8)
        passes = spy.call_count
    no_double_passes = int(r1["iterations"]) // 10
    assert passes < no_double_passes
    assert abs(float(r1["value"]) - float(r0["value"])) <= 1e-10
