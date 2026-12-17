"""§291 (d)-(f) oracle, agreement, and tie-handling tests for wasserstein_robust_design(method='interior')."""
import math
import torch

from torchoed.solvers.wasserstein import wasserstein_robust_design


def test_wasserstein_interior_closed_form_oracle():
    s2 = math.sqrt(2.0)
    F = torch.tensor([[[1.0], [s2]], [[s2], [1.0]]], dtype=torch.float64)
    logdet_opt = torch.zeros(2, dtype=torch.float64)
    pi = torch.tensor([0.25, 0.75], dtype=torch.float64)
    cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)

    u = 0.35
    x_star = 0.95
    v_star = u * math.log(2.0 - x_star) + (1.0 - u) * math.log(1.0 + x_star)
    r1 = wasserstein_robust_design(F, logdet_opt, pi, cost, 0.1, method="interior")
    assert r1["upper"] - r1["value"] <= 1e-6
    assert abs(float(r1["weights"][0]) - x_star) <= 1e-6
    assert abs(r1["value"] - v_star) <= 1e-6

    r2 = wasserstein_robust_design(F, logdet_opt, pi, cost, 0.3, method="interior")
    assert r2["upper"] - r2["value"] <= 1e-6
    assert abs(float(r2["weights"][0]) - 0.5) <= 1e-6
    assert abs(r2["value"] - math.log(1.5)) <= 1e-6

    r0 = wasserstein_robust_design(F, logdet_opt, pi, cost, 0.0, method="interior")
    assert r0["upper"] - r0["value"] <= 1e-6
    assert abs(float(r0["weights"][0]) - 1.0) <= 1e-5
    assert abs(r0["value"] - 0.75 * math.log(2.0)) <= 1e-6


def test_wasserstein_interior_agreement_and_ties():
    cases = [
        ("rand", 2916, 3, 20, 2, 0.1),
        ("rand", 2917, 4, 25, 3, 0.25),
        ("rand", 2918, 5, 30, 3, 0.4),
        ("cyclic", 2919, 4, 24, 3, 5.0),
    ]
    for kind, seed, K, m, p, eps in cases:
        g = torch.Generator().manual_seed(seed)
        if kind == "cyclic":
            base = torch.randn(m, p, dtype=torch.float64, generator=g)
            F = torch.stack([torch.roll(base, shifts=k * (m // K), dims=0) for k in range(K)])
            pi = torch.full((K,), 1.0 / K, dtype=torch.float64)
            cost = 1.0 - torch.eye(K, dtype=torch.float64)
        else:
            F = torch.randn(K, m, p, dtype=torch.float64, generator=g)
            pi = torch.rand(K, dtype=torch.float64, generator=g) + 0.1
            pi /= pi.sum()
            c_raw = torch.rand((K, K), dtype=torch.float64, generator=g) + 0.1
            cost = 0.5 * (c_raw + c_raw.T)
            cost.fill_diagonal_(0.0)
        logdet_opt = torch.zeros(K, dtype=torch.float64)
        ri = wasserstein_robust_design(F, logdet_opt, pi, cost, eps, method="interior")
        rm = wasserstein_robust_design(F, logdet_opt, pi, cost, eps, delta=1e-6, iters=300, method="mirror_prox")
        assert ri["value"] <= ri["upper"] + 1e-12
        assert ri["upper"] - ri["value"] <= 1e-6
        assert max(ri["value"], rm["value"]) <= min(ri["upper"], rm["upper"]) + 1e-10
