import pytest
import torch

from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_evaluate, _maximin_screen_a
from torchoed.solvers.maximin import _maximin_locals


def _exp_decay_F(K: int, m: int) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)
    eb = torch.exp(-b[:, None] * x[None, :])
    return torch.stack((eb, -x[None, :] * eb), dim=-1)


def _info_matrices(F: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    supp = w > 0
    return torch.einsum("kmi,m,kmj->kij", F[:, supp], w[supp], F[:, supp])


def test_scalar_oracle_302():
    sens = torch.tensor([[1.0, 0.25], [1.0, 0.25]], dtype=torch.float64)
    values = torch.tensor([1.0, 1.0], dtype=torch.float64)
    local = torch.tensor([1.0, 1.0], dtype=torch.float64)
    bounds = torch.tensor([1.0, 1.0], dtype=torch.float64)
    lam = torch.tensor([1.0, 0.0], dtype=torch.float64)
    M = torch.tensor([[[1.0]], [[1.0]]], dtype=torch.float64)
    screened = _maximin_screen_a(sens, values, local, bounds, lam, M)
    assert screened.tolist() == [False, True]


def test_safety_against_reference_optima_a():
    specs = [
        (0, 2, 2, False),
        (1, 2, 3, False),
        (2, 3, 2, False),
        (3, 3, 3, True),
        (4, 5, 2, False),
        (5, 5, 3, False),
    ]
    m = 300
    for seed, K, p, dup in specs:
        gen = torch.Generator().manual_seed(seed)
        F = torch.randn((K, m, p), dtype=torch.float64, generator=gen)
        if dup:
            F[-1] = F[0]
        w_star = maximin_design(F, "A", method="interior", tol=1e-10)["weights"]
        local, bounds = _maximin_locals(F, "A", None, 1e-10, 100_000)
        unif = torch.full((m,), 1.0 / m, dtype=torch.float64)
        lam_u = torch.full((K,), 1.0 / K, dtype=torch.float64)
        designs = [(unif, lam_u, "unif")]
        for tol in (1e-3, 1e-6):
            sol = maximin_design(F, "A", method="interior", tol=tol)
            designs.append((sol["weights"], sol["lam"], f"tol={tol}"))
        for w, lam, label in designs:
            sens, cert = _maximin_evaluate(F, w, "A", None, lam, local, bounds)
            M = _info_matrices(F, w)
            scr = _maximin_screen_a(sens, cert["scenario_values"], local, bounds, lam, M)
            if bool(scr.any()):
                assert float(w_star[scr].max().item()) <= 1e-7
            if K == 2 and label == "tol=1e-6":
                assert int(scr.sum().item()) >= 1


def test_end_to_end_exp_decay_screening_a():
    F = _exp_decay_F(K=3, m=5_001)
    res_f = maximin_design(F, "A", method="interior", screen=False)
    res_t = maximin_design(F, "A", method="interior", screen=True)
    assert res_f["reason"] == "certified"
    assert res_t["reason"] == "certified"
    assert abs(res_t["worst_efficiency_lower"] - res_f["worst_efficiency_lower"]) <= 1e-6
    assert res_t["screened"] >= 0
    w, lam = res_t["weights"], res_t["lam"]
    local, bounds = _maximin_locals(F, "A", None, 1e-10, 100_000)
    sens, cert = _maximin_evaluate(F, w, "A", None, lam, local, bounds)
    M = _info_matrices(F, w)
    mask = _maximin_screen_a(sens, cert["scenario_values"], local, bounds, lam, M)
    assert int(mask.sum().item()) >= 1
    w_ref = maximin_design(F, "A", method="interior", tol=1e-10)["weights"]
    assert float(w_ref[mask].max().item()) <= 1e-7


def test_screen_a_validation_errors():
    F = torch.randn((2, 20, 2), dtype=torch.float64)
    with pytest.raises(ValueError):
        maximin_design(F, "I", method="interior", screen=True)
    with pytest.raises(ValueError):
        maximin_design(F, "A", method="interior", scan="float32", screen=True)
