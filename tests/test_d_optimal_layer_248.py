"""Independent restricted Newton and closed-form §248 derivative checks."""

import torch

from torchoed import d_optimal_layer


def restricted(F, S, start):
    Fs = F[S]
    w = start[S].clone()
    k, p = Fs.shape
    one = F.new_ones(k)
    for _ in range(12):
        M = Fs.mT @ (w[:, None] * Fs)
        gram = Fs @ torch.linalg.solve(M, Fs.mT)
        residual = torch.cat((gram.diagonal() - p, (w.sum() - 1).reshape(1)))
        if float(residual.norm()) <= 1e-14:
            return torch.zeros_like(start).masked_scatter(S, w), M
        J = F.new_zeros((k + 1, k + 1))
        J[:-1, :-1], J[:-1, -1], J[-1, :-1] = -gram.square(), -one, one
        w -= torch.linalg.solve(J, residual)[:-1]
    raise AssertionError(f"restricted Newton residual {float(residual.norm())}")


def test_d_optimal_layer_finite_difference():
    rng = torch.Generator().manual_seed(248)
    theta = torch.zeros((), dtype=torch.float64)
    certified, maximum = 0, 0.
    for i in range(10):
        m, p = 6 + i % 7, 2 + i % 2
        base, direction = torch.randn(2, m, p, generator=rng, dtype=theta.dtype)
        sol = d_optimal_layer(base)
        if not sol["certified"]:
            continue
        certified += 1
        S, w = sol["support"], sol["weights"]
        h = 1e-6
        plus = restricted(base + h * direction, S, w)
        minus = restricted(base - h * direction, S, w)

        def function(z):
            result = d_optimal_layer(base + z * direction)
            return result["weights"], result["information"]

        derivatives = torch.autograd.functional.jacobian(function, theta)
        for actual, y_plus, y_minus in zip(derivatives, plus, minus):
            fd = (y_plus - y_minus) / (2 * h)
            if max(float(fd.norm()), float(actual.norm())) < 1e-8:
                torch.testing.assert_close(actual, fd, atol=1e-8, rtol=0)
            else:
                relative = float((actual - fd).norm() / fd.norm())
                maximum = max(maximum, relative)
                assert relative <= 1e-6
    print(f"certified {certified}/10, maximum relative FD error {maximum:.12g}")
    assert certified >= 7


def test_d_optimal_layer_quadratic():
    theta = torch.tensor(.5, dtype=torch.float64)
    def layer(z):
        x = torch.stack((z.new_tensor(-1.), -z, z.new_tensor(0.), z, z.new_tensor(1.)))
        return d_optimal_layer(torch.stack((torch.ones_like(x), x, x.square()), dim=1))

    result = layer(theta)
    assert result["certified"]
    assert result["support"].nonzero().flatten().tolist() == [0, 2, 4]
    torch.testing.assert_close(result["weights"], theta.new_tensor([1/3, 0, 1/3, 0, 1/3]), rtol=0, atol=1e-8)
    expected = theta.new_tensor([[1, 0, 2/3], [0, 2/3, 0], [2/3, 0, 2/3]])
    torch.testing.assert_close(result["information"], expected, rtol=0, atol=1e-8)
    dw, dM = torch.autograd.functional.jacobian(lambda z: (layer(z)["weights"], layer(z)["information"]), theta)
    torch.testing.assert_close(dw, torch.zeros_like(dw), rtol=0, atol=1e-8)
    torch.testing.assert_close(dM, torch.zeros_like(dM), rtol=0, atol=1e-8)


def test_d_optimal_layer_duplicate():
    F = torch.tensor([[1., 0.], [0., 1.], [1., 0.]], dtype=torch.float64, requires_grad=True)
    result = d_optimal_layer(F)
    assert not result["certified"]
    assert not result["weights"].requires_grad
    assert not result["information"].requires_grad
