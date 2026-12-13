import time

import pytest
import torch

from torchoed import approximate_design, entropic_d_layer


def _features(m, p, seed):
    return torch.randn(m, p, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


@pytest.mark.parametrize("m,p,tau,seed", [(5, 2, 1., 249), (8, 3, .1, 250), (8, 2, .1, 251)])
def test_gradcheck(m, p, tau, seed):
    features = _features(m, p, seed).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda F: entropic_d_layer(F, tau, tol=1e-13)["weights"], (features,))


def test_quadratic_oracle():
    theta = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    x = theta.new_tensor([-1., 0., 1.])
    F = torch.stack((torch.ones_like(x), theta * x), dim=1)
    result = entropic_d_layer(F, .1)
    weights = result["weights"]
    a = 0.49998865285064592475050863385065029346371816660238
    center = 0.000022694298708150498982732298699413072563666795235331
    torch.testing.assert_close(weights, x.new_tensor([a, center, a]), atol=1e-12, rtol=0)
    derivatives = [torch.autograd.grad(w, theta, retain_graph=True)[0] for w in weights]
    assert torch.stack(derivatives).abs().max() <= 1e-10
    print("§249 (f):", result["iterations"], result["kkt_residual"])


def test_dense_bordered_adjoint():
    F = _features(40, 4, 252).requires_grad_()
    upstream = _features(40, 1, 253).flatten()
    tau = .5
    result = entropic_d_layer(F, tau)
    actual = torch.autograd.grad(result["weights"] @ upstream, F)[0]
    F = F.detach()
    w = result["weights"].detach()
    Bf = torch.linalg.solve(result["information"].detach(), F.mT).mT
    K = F @ Bf.mT
    d = K.diagonal()
    stationarity = d - tau * w.log()
    assert (stationarity - w @ stationarity).abs().max() <= 1e-10
    G = torch.diag(tau / w) + K.square()
    bordered = F.new_ones((41, 41))
    bordered[:-1, :-1] = -G
    bordered[-1, -1] = 0
    lam = torch.linalg.solve(bordered, torch.cat((upstream, F.new_zeros(1))))[:-1]
    expected = torch.empty_like(F)
    for i in range(F.shape[0]):
        for j in range(F.shape[1]):
            E = w[i] * (torch.outer(torch.eye(4, dtype=F.dtype)[j], F[i])
                        + torch.outer(F[i], torch.eye(4, dtype=F.dtype)[j]))
            b = -torch.einsum("ni,ij,nj->n", Bf, E, Bf)
            b[i] += 2 * Bf[i, j]
            expected[i, j] = -(lam @ b)
    assert (actual - expected).norm() / expected.norm() <= 1e-9


@pytest.mark.parametrize("seed,tau", [(254, .5), (255, .05), (256, .5), (257, .05), (258, .5)])
def test_regularization_bound(seed, tau):
    F = _features(30, 3, seed)
    result = entropic_d_layer(F, tau)
    best = approximate_design(F, "D", tol=1e-12)["weights"]
    logdet = torch.linalg.slogdet(F.mT @ (best[:, None] * F)).logabsdet
    assert result["logdet"] >= logdet - tau * F.new_tensor(30).log() - 1e-10


def test_scale():
    F = _features(100_000, 10, 259).requires_grad_()
    start = time.perf_counter()
    result = entropic_d_layer(F, .1)
    result["information"].trace().backward()
    assert torch.isfinite(F.grad).all()
    print("m=100000:", time.perf_counter() - start, result["iterations"], result["kkt_residual"])


def test_small_tau_damps_rank_losing_trials():
    for seed in range(6):
        result = entropic_d_layer(_features(30, 5, seed), .01)
        assert result["kkt_residual"] <= 5e-12
