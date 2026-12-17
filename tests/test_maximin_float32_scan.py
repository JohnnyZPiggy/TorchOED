import pytest
import torch

from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_evaluate
from torchoed.solvers.maximin import _maximin_locals


def _exp_decay_F(m: int, K: int = 3) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)[:, None]
    e = torch.exp(-b * x[None, :])
    return torch.stack((e, -x[None, :] * e), dim=-1)


def _rand_F(m: int = 5_000, K: int = 3, p: int = 5) -> torch.Tensor:
    g = torch.Generator().manual_seed(2087)
    return torch.randn((K, m, p), generator=g, dtype=torch.float64)


@pytest.mark.parametrize("criterion", ["D", "A"])
@pytest.mark.parametrize("kind", ["exp", "rand"])
def test_maximin_evaluate_float32_matches_float64_oracle(criterion: str, kind: str) -> None:
    F = _exp_decay_F(5_001, K=3) if kind == "exp" else _rand_F(5_000, K=3, p=5)
    K, m, _ = F.shape
    local, bounds = _maximin_locals(F, criterion, None, 1e-9, 50_000)
    lam = torch.full((K,), 1.0 / K, dtype=torch.float64)
    w_unif = torch.full((m,), 1.0 / m, dtype=torch.float64)
    short = maximin_design(F, criterion, method="interior", tol=1e-2, max_iter=20)
    for w, lam_cur in ((w_unif, lam), (short["weights"], short["lam"])):
        _, c64 = _maximin_evaluate(F, w, criterion, None, lam_cur, local, bounds, scan="float64")
        _, c32 = _maximin_evaluate(F, w, criterion, None, lam_cur, local, bounds, scan="float32")
        assert "scan_candidates" not in c64
        assert 1 <= c32["scan_candidates"] < m
        assert abs(c32["ratio_bound"] - c64["ratio_bound"]) <= 1e-12 * max(1.0, abs(c64["ratio_bound"]))
        assert abs(c32["worst_efficiency_lower"] - c64["worst_efficiency_lower"]) <= 1e-12 * max(
            1.0, abs(c64["worst_efficiency_lower"])
        )


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_maximin_design_float32_matches_float64(criterion: str) -> None:
    F = _exp_decay_F(5_001, K=3)
    r64 = maximin_design(F, criterion, method="interior", scan="float64")
    r32 = maximin_design(F, criterion, method="interior", scan="float32")
    assert r32["reason"] == r64["reason"]
    assert abs(r32["ratio_bound"] - r64["ratio_bound"]) <= 1e-9


def test_maximin_design_float32_invalid_combos_raise() -> None:
    F = _exp_decay_F(100, K=2)
    B = torch.eye(2, dtype=torch.float64).expand(2, 2, 2).clone()
    with pytest.raises(ValueError):
        maximin_design(F, "I", B=B, method="interior", scan="float32")
    with pytest.raises(ValueError):
        maximin_design(F, "D", method="frank_wolfe", scan="float32")
