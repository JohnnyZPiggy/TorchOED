import math
import pytest
import torch

from torchoed.solvers.sensor import _psi_and_grad, sensor_placement


def test_sensor_placement_exact_oracle():
    G = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64)
    K = G @ G.T
    w0 = torch.full((4,), 0.5, dtype=torch.float64)
    psi0, g0 = _psi_and_grad(K, w0, 1.0)
    assert abs(psi0 - math.log(27.0 / 4.0)) <= 1e-14
    assert torch.allclose(g0, torch.tensor([5.0 / 9.0, 5.0 / 9.0, 5.0 / 9.0, 1.0], dtype=torch.float64), atol=1e-14)
    assert abs(float(g0.topk(2).values.sum() - (g0 * w0).sum()) - 2.0 / 9.0) <= 1e-14

    res = sensor_placement(K, 2, sigma=1.0, tol=1e-12)
    assert res["reason"] == "certified"
    psi_star = math.log(208.0 / 27.0)
    assert torch.allclose(res["weights"], torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0], dtype=torch.float64), atol=1e-5)
    assert abs(res["value"] - psi_star) <= 1e-10 * abs(psi_star)
    assert res["value"] + res["gap"] >= psi_star - 1e-14


def _make_instances():
    gen = torch.Generator().manual_seed(198)
    out = []
    for _ in range(5):
        G = torch.randn(12, 30, generator=gen, dtype=torch.float64)
        A = torch.randn(30, 30, generator=gen, dtype=torch.float64)
        Gamma = (A @ A.T) / 30.0 + 0.5 * torch.eye(30, dtype=torch.float64)
        out.append((G, Gamma, G @ Gamma @ G.T))
    return out


def test_large_side_identity_and_autograd():
    gen = torch.Generator().manual_seed(199)
    inv_s2 = 2.0
    for G, Gamma, K in _make_instances():
        U = torch.linalg.cholesky(Gamma).T @ G.T
        w = torch.rand(12, generator=gen, dtype=torch.float64)
        w = (w * (4.0 / w.sum())).clamp(0.0, 1.0)
        psi_small, g_small = _psi_and_grad(K, w, inv_s2)
        w_var = w.clone().requires_grad_(True)
        psi_dense = torch.linalg.slogdet(torch.eye(30, dtype=torch.float64) + inv_s2 * (U * w_var) @ U.T).logabsdet
        (g_dense,) = torch.autograd.grad(psi_dense, w_var)
        assert abs(psi_small - float(psi_dense.detach())) <= 1e-10
        assert torch.allclose(g_small, g_dense, atol=1e-9, rtol=1e-9)


def test_certificate_validity_and_validation():
    gen = torch.Generator().manual_seed(200)
    sigma, inv_s2 = math.sqrt(0.5), 2.0
    for _, _, K in _make_instances():
        res = sensor_placement(K, 4, sigma=sigma, tol=1e-8)
        bound = res["value"] + res["gap"]
        for _ in range(200):
            v1, v2 = torch.zeros(12, dtype=torch.float64), torch.zeros(12, dtype=torch.float64)
            v1[torch.randperm(12, generator=gen)[:4]] = 1.0
            v2[torch.randperm(12, generator=gen)[:4]] = 1.0
            a = float(torch.rand(1, generator=gen))
            assert _psi_and_grad(K, a * v1 + (1.0 - a) * v2, inv_s2)[0] <= bound + 1e-12
    with pytest.raises(ValueError):
        sensor_placement(torch.eye(3, dtype=torch.float64), 0)
    with pytest.raises(ValueError):
        sensor_placement(torch.ones(2, 3, dtype=torch.float64), 1)


def test_woodbury_update_oracle():
    from torchoed.solvers.sensor import _psi_grad_r, _woodbury_step

    gen = torch.Generator().manual_seed(14480)
    for m, n_col in ((30, 400), (400, 10)):
        G = torch.randn((m, n_col), generator=gen, dtype=torch.float64) / (n_col**0.5)
        K = G @ G.T
        inv_s2 = 2.5
        k = min(10, m // 3)
        w = torch.full((m,), float(k) / m, dtype=torch.float64)
        psi, _, R = _psi_grad_r(K, w, inv_s2)
        for step in range(200):
            i = int(torch.randint(0, m, (), generator=gen))
            j = int(torch.randint(0, m - 1, (), generator=gen))
            if j >= i:
                j += 1
            t_max = min(1.0 - float(w[i]), float(w[j]))
            if t_max <= 0.0:
                continue
            tau = t_max if step % 5 == 0 else t_max * float(torch.rand((), generator=gen))
            w[i] = float(w[i]) + tau
            w[j] = float(w[j]) - tau
            psi, ok = _woodbury_step(R, psi, i, j, tau, inv_s2)
            assert ok
        B = torch.eye(m, dtype=torch.float64) + inv_s2 * (w[:, None] * K)
        R_ref = torch.linalg.solve(B.T, K.T).T
        s = w.clamp_min(0.0).sqrt()
        psi_ref = float(torch.linalg.slogdet(torch.eye(m, dtype=torch.float64) + inv_s2 * (s[:, None] * K * s[None, :])).logabsdet)
        torch.testing.assert_close(R, R_ref, rtol=1e-9, atol=1e-9)
        assert abs(psi - psi_ref) <= 1e-9


def _fresh_reference(K: torch.Tensor, k: int, tol: float) -> tuple[torch.Tensor, int]:
    from torchoed.solvers.sensor import _psi_grad_z

    m = K.shape[0]
    w = K.new_full((m,), float(k) / m)
    neg_inf, pos_inf = K.new_full((), float("-inf")), K.new_full((), float("inf"))
    for it in range(10_000):
        _, g, Z = _psi_grad_z(K, w, 1.0)
        if float(g.topk(k).values.sum() - (g * w).sum()) <= tol:
            return w, it
        i = int(torch.where(w < 1.0, g, neg_inf).argmax())
        j = int(torch.where(w > 0.0, g, pos_inf).argmin())
        wi, wj = float(w[i]), float(w[j])
        t_max, qii, qjj = min(1.0 - wi, wj), float(g[i]), float(g[j])
        qij = float(K[i, j]) - float((Z[:, i] * Z[:, j]).sum())
        a, b = qii - qjj, qii * qjj - qij * qij
        if a - 2.0 * b * t_max >= 0.0:
            w[i] = 1.0 if 1.0 - wi <= wj else min(1.0, wi + t_max)
            w[j] = 0.0 if wj <= 1.0 - wi else max(0.0, wj - t_max)
        else:
            t = a / (2.0 * b)
            w[i], w[j] = wi + t, wj - t
    return w, 10_000


def test_woodbury_same_trajectory():
    G_or = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64)
    K_or = G_or @ G_or.T
    r_or = sensor_placement(K_or, 2, sigma=1.0, tol=1e-12)
    w_or_ref, it_or_ref = _fresh_reference(K_or, 2, 1e-12)
    assert r_or["reason"] == "certified" and abs(int(r_or["iterations"]) - 38) <= 1 and abs(int(r_or["iterations"]) - it_or_ref) <= 1
    assert isinstance(r_or["weights"], torch.Tensor)
    torch.testing.assert_close(r_or["weights"], w_or_ref, atol=1e-9, rtol=0.0)

    g60 = torch.Generator().manual_seed(1448)
    G60 = torch.randn((60, 100), generator=g60, dtype=torch.float64)
    K60 = G60 @ G60.T
    r60 = sensor_placement(K60, 10, sigma=1.0, tol=1e-8)
    w60_ref, it60_ref = _fresh_reference(K60, 10, 1e-8)
    assert r60["reason"] == "certified" and r60["iterations"] == 238 and it60_ref == 238
    assert isinstance(r60["weights"], torch.Tensor)
    torch.testing.assert_close(r60["weights"], w60_ref, atol=1e-9, rtol=0.0)
