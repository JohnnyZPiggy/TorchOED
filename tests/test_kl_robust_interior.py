"""§291 oracle, agreement, and tie-handling tests for kl_robust_design(method='interior')."""
import math
import torch

from torchoed.solvers.kl_robust import kl_robust_design


def _binary_kl(u: float) -> float:
    return u * math.log(4.0 * u) + (1.0 - u) * math.log(4.0 * (1.0 - u) / 3.0)


def _bisect_u(rho: float) -> float:
    lo, hi = 0.25, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binary_kl(mid) < rho:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_kl_interior_closed_form_oracle():
    s2 = math.sqrt(2.0)
    F = torch.tensor([[[1.0], [s2]], [[s2], [1.0]]], dtype=torch.float64)
    q = torch.tensor([0.25, 0.75], dtype=torch.float64)
    c = torch.zeros(2, dtype=torch.float64)

    u = _bisect_u(0.06)
    x_star = min(max(2.0 - 3.0 * u, 0.0), 1.0)
    v_star = u * math.log(2.0 - x_star) + (1.0 - u) * math.log(1.0 + x_star)
    assert abs(x_star - 0.775148) <= 1e-6
    assert abs(v_star - 0.4223843952) <= 1e-9

    r1 = kl_robust_design(F, q, 0.06, c=c, method="interior", tol=1e-7)
    assert r1["upper"] - r1["value"] <= 1e-7
    assert abs(float(r1["weights"][0]) - x_star) <= 1e-6
    assert abs(r1["value"] - v_star) <= 1e-6

    r2 = kl_robust_design(F, q, 0.3, c=c, method="interior", tol=1e-7)
    assert r2["upper"] - r2["value"] <= 1e-7
    assert abs(float(r2["weights"][0]) - 0.5) <= 1e-6
    assert abs(r2["value"] - math.log(1.5)) <= 1e-6

    r0 = kl_robust_design(F, q, 0.0, c=c, method="interior", tol=1e-7)
    assert r0["upper"] - r0["value"] <= 1e-7
    assert abs(float(r0["weights"][0]) - 1.0) <= 1e-5
    assert abs(r0["value"] - 0.75 * math.log(2.0)) <= 1e-6


def test_kl_interior_agreement_and_ties():
    cases = [
        ("rand", 2910, 3, 20, 2, 0.05),
        ("rand", 2911, 4, 25, 3, 0.2),
        ("rand", 2912, 5, 30, 3, 0.5),
        ("rand", 2913, 6, 40, 2, 1.0),
        ("cyclic", 2914, 4, 24, 3, 3.0),
        ("cyclic", 2915, 6, 30, 3, 3.0),
    ]
    for kind, seed, K, m, p, rho in cases:
        g = torch.Generator().manual_seed(seed)
        if kind == "cyclic":
            base = torch.randn(m, p, dtype=torch.float64, generator=g)
            F = torch.stack([torch.roll(base, shifts=k * (m // K), dims=0) for k in range(K)])
            q = torch.full((K,), 1.0 / K, dtype=torch.float64)
        else:
            F = torch.randn(K, m, p, dtype=torch.float64, generator=g)
            q = torch.rand(K, dtype=torch.float64, generator=g) + 0.1
            q /= q.sum()
        ri = kl_robust_design(F, q, rho, method="interior", tol=1e-6)
        rm = kl_robust_design(F, q, rho, method="mirror_prox", steps=250, tol=1e-4)
        assert ri["value"] <= ri["upper"] + 1e-12
        assert ri["upper"] - ri["value"] <= 1e-6
        assert max(ri["value"], rm["value"]) <= min(ri["upper"], rm["upper"]) + 1e-11
