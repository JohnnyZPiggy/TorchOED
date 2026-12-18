import pytest
import torch

import torchoed.solvers.interior_point as ip
from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_lazy_upper


def _exp_decay_F(K: int, m: int) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)
    eb = torch.exp(-b[:, None] * x[None, :])
    return torch.stack((eb, -x[None, :] * eb), dim=-1)


def test_hand_example_306():
    M = torch.tensor([[[1.0]], [[1.0]]], dtype=torch.float64)
    N = torch.tensor([[[2.0]], [[0.5]]], dtype=torch.float64)
    lam = torch.tensor([1.0, 0.0], dtype=torch.float64)
    lam_new = torch.tensor([0.5, 0.5], dtype=torch.float64)
    s = torch.tensor([2.0], dtype=torch.float64)
    Dm = torch.tensor([3.0], dtype=torch.float64)
    u = _maximin_lazy_upper(s, Dm, lam, lam_new, M, N, "D")
    expected = 3.75 * (1.0 + 1e-9)
    assert abs(float(u.item()) - expected) <= 1e-15 * expected
    assert float(u.item()) >= 3.5
    u_same = _maximin_lazy_upper(s, Dm, lam, lam, M, M, "D")
    expected_same = 2.0 * (1.0 + 1e-9)
    assert abs(float(u_same.item()) - expected_same) <= 1e-15 * expected_same


def test_bound_oracle_306():
    configs = [
        (0, 5, 2, "D", 0.0, 1e-3),
        (1, 5, 3, "A", 0.0, 1e-1),
        (2, 20, 2, "D", 0.5, 1e-3),
        (3, 20, 3, "A", 0.5, 1e-1),
        (4, 60, 2, "D", 0.9, 1e-3),
        (5, 60, 3, "A", 0.9, 1e-1),
        (6, 5, 3, "D", 0.5, 1e-1),
        (7, 20, 2, "A", 0.0, 1e-3),
        (8, 60, 2, "A", 0.5, 1e-3),
        (9, 60, 3, "D", 0.0, 1e-1),
        (10, 20, 3, "D", 0.9, 1e-3),
        (11, 5, 2, "A", 0.9, 1e-1),
    ]
    m = 2000
    for seed, K, p, crit, zero_frac, t in configs:
        g = torch.Generator().manual_seed(seed)
        F = torch.randn((K, m, p), dtype=torch.float64, generator=g)
        w = torch.rand(m, dtype=torch.float64, generator=g)
        w = w / w.sum()
        v = torch.zeros(m, dtype=torch.float64)
        idx_v = torch.randperm(m, generator=g)[:20]
        rv = torch.rand(20, dtype=torch.float64, generator=g)
        v[idx_v] = rv / rv.sum()
        w_new = (1.0 - t) * w + t * v
        M = torch.einsum("kmi,m,kmj->kij", F, w, F)
        N = torch.einsum("kmi,m,kmj->kij", F, w_new, F)
        lam = torch.rand(K, dtype=torch.float64, generator=g)
        n_zero = int(round(zero_frac * K))
        if n_zero > 0:
            lam[:n_zero] = 0.0
        lam = lam / lam.sum()
        lam_new = torch.rand(K, dtype=torch.float64, generator=g)
        if n_zero > 0:
            lam_new[: n_zero // 2] = 0.0
        lam_new = lam_new / lam_new.sum()
        Minv = torch.linalg.inv(M)
        Ninv = torch.linalg.inv(N)
        if crit == "D":
            x = torch.einsum("kmi,kij,kmj->km", F, Minv, F)
            x_new = torch.einsum("kmi,kij,kmj->km", F, Ninv, F)
        else:
            U = torch.rand(K, dtype=torch.float64, generator=g) + 0.5
            x = (torch.einsum("kij,kmj->kmi", Minv, F) ** 2).sum(-1) / U[:, None]
            x_new = (torch.einsum("kij,kmj->kmi", Ninv, F) ** 2).sum(-1) / U[:, None]
        s = (lam[:, None] * x).sum(0)
        Dm = x.amax(0)
        score_new = (lam_new[:, None] * x_new).sum(0)
        u = _maximin_lazy_upper(s, Dm, lam, lam_new, M, N, crit)
        assert bool((u >= score_new).all())


@pytest.mark.parametrize("kind", ["exp_decay", "gaussian"])
@pytest.mark.parametrize("crit", ["D", "A"])
def test_lazy_identical_results_306(monkeypatch, kind, crit):
    if kind == "exp_decay":
        F = _exp_decay_F(3, 20_001)
    else:
        g = torch.Generator().manual_seed(0)
        F = torch.randn((5, 12_000, 2), dtype=torch.float64, generator=g)
    m = F.shape[1]
    monkeypatch.setattr(ip, "_LAZY_MIN_M", 0)
    sol_lazy = maximin_design(F, crit, method="interior", screen=True)
    monkeypatch.setattr(ip, "_LAZY_MIN_M", 10**12)
    sol_full = maximin_design(F, crit, method="interior", screen=True)
    assert sol_lazy["reason"] == sol_full["reason"]
    assert sol_lazy["iterations"] == sol_full["iterations"]
    assert torch.allclose(sol_lazy["weights"], sol_full["weights"], atol=1e-12, rtol=0.0)
    assert abs(float(sol_lazy["ratio_bound"]) - float(sol_full["ratio_bound"])) <= 1e-12
    assert abs(float(sol_lazy["worst_efficiency_lower"]) - float(sol_full["worst_efficiency_lower"])) <= 1e-12
    assert min(sol_lazy["_lazy_evals"]) < m // 2
