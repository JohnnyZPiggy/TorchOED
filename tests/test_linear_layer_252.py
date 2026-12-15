import pytest
import torch

from torchoed import approximate_design, linear_optimal_layer


def test_quadratic_oracle():
    theta = torch.tensor(.5, dtype=torch.float64, requires_grad=True)
    one = theta.new_ones(())
    x = torch.stack((-one, -theta, theta.new_zeros(()), theta, one))
    F = torch.stack((torch.ones_like(x), x, x.square()), 1)
    result = linear_optimal_layer(F)
    assert result["certified"]
    expected = x.new_tensor([.25, 0, .5, 0, .25])
    torch.testing.assert_close(result["weights"], expected, atol=1e-10, rtol=0)
    assert float(result["value"].detach()) == pytest.approx(8, abs=1e-10, rel=0)
    for value in (result["value"], *result["weights"]):
        assert abs(float(torch.autograd.grad(value, theta, retain_graph=True)[0])) <= 1e-9


@pytest.mark.parametrize("m,p,weighted", [(8, 2, False), (12, 3, True), (20, 4, True)])
def test_joint_feature_and_moment_gradient(m, p, weighted):
    # Seed 200 gives a certified support in each of the three shapes.
    g = torch.Generator().manual_seed(200)
    F = torch.randn(m, p, generator=g, dtype=torch.float64)
    G = torch.randn(p, p, generator=g, dtype=F.dtype)
    dF = torch.randn(m, p, generator=g, dtype=F.dtype)
    dG = torch.randn(p, p, generator=g, dtype=F.dtype)
    c = torch.randn(p, generator=g, dtype=F.dtype)
    c /= c.norm()
    eye = torch.eye(p, dtype=F.dtype)

    def value(theta):
        design = F + theta*dF
        factor = G + theta*dG
        W = factor@factor.mT + eye/2 if weighted else None
        result = linear_optimal_layer(design, W, tol=1e-13)
        assert result["certified"]
        return c@result["information"]@c

    theta = F.new_zeros((), requires_grad=True)
    derivative = torch.autograd.grad(value(theta), theta)[0]
    h = 1e-6
    central = (value(h)-value(-h))/(2*h)
    error = float((derivative-central).abs()/central.abs())
    print(f"{m}x{p} relative error {error:.6g}")
    assert error <= 1e-6


def test_gradcheck():
    features = torch.randn(10, 3, generator=torch.Generator().manual_seed(200),
                           dtype=torch.float64, requires_grad=True)
    assert linear_optimal_layer(features)["certified"]
    assert torch.autograd.gradcheck(lambda F: linear_optimal_layer(F)["information"], (features,))


def test_early_stop_support_soundness():
    g = torch.Generator().manual_seed(252)
    for index in range(20):
        p = 2 + index % 3
        F = torch.randn(8 + index % 13, p, generator=g, dtype=torch.float64)
        R = torch.randn(p, p, generator=g, dtype=F.dtype)
        W = R@R.mT + torch.eye(p, dtype=F.dtype)/2 if index % 2 else None
        reference = approximate_design(F, "A" if W is None else "I", B=W, tol=1e-14)["weights"]
        for limit in (50, 500):
            result = linear_optimal_layer(F, W, max_iter=limit)
            if result["certified"]:
                assert torch.equal(result["support"], reference > 1e-9)
