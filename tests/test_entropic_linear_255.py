"""Tests for §255 entropy-regularized A/I-optimal differentiable layer (`entropic_linear_layer`)."""

import torch

from torchoed import approximate_design, entropic_linear_layer


def _random_spd(p: int, gen: torch.Generator) -> torch.Tensor:
    A = torch.randn(p, p, generator=gen, dtype=torch.float64)
    return A @ A.T + 0.5 * torch.eye(p, dtype=torch.float64)


def test_oracle_255_f():
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    theta = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    F = torch.stack((torch.ones_like(x), theta * x), dim=1)
    w = entropic_linear_layer(F, tau=0.1, tol=1e-14)["weights"]
    t_ref, dt_ref = 0.0000226891511996670899051551675252, 0.000453587480539484577184583787753
    w_ref = torch.tensor([(1.0 - t_ref) / 2.0, t_ref, (1.0 - t_ref) / 2.0], dtype=torch.float64)
    assert abs(float(w[1].detach()) - t_ref) <= 1e-12 * t_ref
    torch.testing.assert_close(w.detach(), w_ref, rtol=1e-12, atol=0.0)
    grads = [float(torch.autograd.grad(w[i], theta, retain_graph=True)[0]) for i in range(3)]
    assert abs(grads[1] - dt_ref) <= 1e-9 * dt_ref
    assert abs(grads[0] + 0.5 * dt_ref) <= 1e-9 * dt_ref and abs(grads[2] + 0.5 * dt_ref) <= 1e-9 * dt_ref


def test_gradcheck_f_and_w():
    gen = torch.Generator().manual_seed(2550)
    F_a = torch.randn(10, 3, generator=gen, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda X: entropic_linear_layer(X, 0.1)["weights"], (F_a,))

    F_i = torch.randn(8, 2, generator=gen, dtype=torch.float64).requires_grad_(True)
    W_base = _random_spd(2, gen)
    S = torch.zeros(2, 2, dtype=torch.float64, requires_grad=True)

    def _fn(X, dS):
        W = W_base + 0.5 * (dS + dS.T)
        return entropic_linear_layer(X, 1.0, W=W)["weights"]

    assert torch.autograd.gradcheck(_fn, (F_i, S))


def _three_instances():
    specs = [(12, 2, 1.0, False, 2551), (20, 3, 0.1, False, 2552), (30, 4, 1.0, True, 2553)]
    out = []
    for m, p, tau, use_w, seed in specs:
        gen = torch.Generator().manual_seed(seed)
        F0 = torch.randn(m, p, generator=gen, dtype=torch.float64)
        F1 = torch.randn(m, p, generator=gen, dtype=torch.float64)
        c = torch.randn(p, generator=gen, dtype=torch.float64)
        W = _random_spd(p, gen) if use_w else None
        out.append((F0, F1, c, tau, W))
    return out


def test_central_differences_oracle():
    h = 1e-6
    for F0, F1, c, tau, W in _three_instances():
        theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        M = entropic_linear_layer(F0 + theta * F1, tau, W=W, tol=1e-14)["information"]
        auto_grad = float(torch.autograd.grad(c @ M @ c, theta)[0])
        with torch.no_grad():
            Mp = entropic_linear_layer(F0 + h * F1, tau, W=W, tol=1e-14)["information"]
            Mm = entropic_linear_layer(F0 - h * F1, tau, W=W, tol=1e-14)["information"]
            fd_grad = float((c @ Mp @ c - c @ Mm @ c) / (2.0 * h))
        rel_err = abs(auto_grad - fd_grad) / max(abs(fd_grad), 1e-12)
        assert rel_err <= 1e-6, f"rel_err={rel_err:.3e} auto={auto_grad} fd={fd_grad}"


def test_regularization_bound_oracle():
    for F0, _, _, tau, W in _three_instances():
        m, p = F0.shape
        out = entropic_linear_layer(F0, tau, W=W, tol=1e-12)
        ref = approximate_design(F0, "A" if W is None else "I", B=W, tol=1e-12)
        w_ref = ref["weights"]
        M_ref = F0.T @ (w_ref[:, None] * F0)
        W_mat = torch.eye(p, dtype=torch.float64) if W is None else W
        phi_ref = float(torch.trace(torch.linalg.solve(M_ref, W_mat)))
        beta = float(ref["efficiency_bound"])
        phi_tau = float(out["value"])
        slack = 1e-9 * max(abs(phi_ref), 1.0)
        assert beta * phi_ref - slack <= phi_tau <= phi_ref + tau * float(F0.new_tensor(m).log()) + slack
