"""Independent §243 step-acceptance and certificate checks."""
import torch

from torchoed import approximate_design
from torchoed.solvers.multiplicative import _burg_step


def _inverse(F, w):
    return torch.linalg.inv(F.mT @ (w[:, None] * F))


def test_section_243_always_accepted_trial():
    generator = torch.Generator().manual_seed(243)
    for _ in range(200):
        p = int(torch.randint(2, 6, (), generator=generator))
        m = int(torch.randint(p + 1, 31, (), generator=generator))
        F = torch.randn(m, p, dtype=torch.float64, generator=generator)
        w = torch.rand(m, dtype=F.dtype, generator=generator)
        small = torch.randperm(m, generator=generator)[:m // 5]
        w[small] = 10 ** (-8 * torch.rand(len(small), generator=generator, dtype=F.dtype))
        w /= w.sum()
        inverse = _inverse(F, w)
        phi = inverse.trace()
        psi = (F @ inverse).square().sum(dim=-1)
        L_hat = max(float(psi.max()), 4 * float(phi))
        v = _burg_step(w, -psi, L_hat)
        ratio = v / w
        right = phi - torch.dot(psi, v - w) + L_hat * (ratio - ratio.log() - 1).sum()
        assert _inverse(F, v).trace() <= right + 1e-12 * right.abs()
        assert ratio.min() >= .5 - 1e-12


def test_section_220_a_quadratic_with_decreasing_trial():
    x = torch.linspace(-1, 1, 5, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    result = approximate_design(F, "A", method="mirror", tol=1e-8, max_iter=10_000)
    w = result["weights"]
    bound = result["efficiency_bound"]
    print("quadratic", result["iterations"], bound)
    # main 9c5f559219f65548dc5c868fcb66290a36cfd36a, same call and 10,000-step cap.
    assert bound > 0.999498049714764
    torch.testing.assert_close(w[[0, 2, 4]], F.new_tensor([.25, .5, .25]), rtol=0, atol=1e-3)
    assert 8 / _inverse(F, w).trace() >= bound - 1e-12


def test_screened_and_unscreened_a_certificates():
    F = torch.randn(400, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(237))
    # main 16380ad75b0798b7add96af1175a8ad3cad86710, same mirror call with cap 1000.
    main_bounds = {0: 0.5439672371151454, 5: 0.5439672371151454}
    # Offline on the same main: approximate_design(F, "A", method="multiplicative", tol=1e-10).
    optimal_trace = 2.569671906190435
    for screen in (0, 5):
        result = approximate_design(F, "A", method="mirror", tol=1e-8, max_iter=1000, screen_every=screen)
        efficiency = optimal_trace / _inverse(F, result["weights"]).trace()
        bound = result["efficiency_bound"]
        print("random", screen, result["iterations"], bound, float(efficiency))
        assert bound >= main_bounds[screen] - 1e-12
        assert bound <= efficiency + 1e-9
    screened = approximate_design(F, "A", method="mirror", screen_every=5, tol=1e-8)
    # Full-certificate regression on the same fixture: plain bound at 100,000 steps.
    assert screened["efficiency_bound"] >= 0.9997547799252633
