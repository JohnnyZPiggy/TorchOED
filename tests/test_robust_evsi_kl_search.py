"""Tests for the KL-ball interior-point search in `robust_evsi` (§261, #1896)."""

import pytest
import torch

from torchoed.criteria.decision import robust_evsi


def test_kl_261_d_bracket():
    p = torch.tensor([0.6, 0.4], dtype=torch.float64)
    P = torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64)
    res = robust_evsi(p, P, torch.eye(2, dtype=torch.float64), ambiguity="kl", radius=0.05, tol=1e-8, max_iter=1)
    lo, hi, ref = float(res["lower"][0]), float(res["upper"][0]), 0.17502064930852478
    assert lo <= ref + 1e-12 and ref <= hi + 1e-12 and hi - lo <= 1e-7


def test_kl_random_instances_brackets():
    tight = 0
    for seed in range(30):
        gen = torch.Generator().manual_seed(18960 + seed)
        K, J, Y = (int(torch.randint(2, hi, (1,), generator=gen).item()) for hi in (9, 6, 21))
        rho = float(0.01 + 0.49 * torch.rand(1, generator=gen, dtype=torch.float64).item())
        p = torch.rand(K, generator=gen, dtype=torch.float64) + 0.05; p = p / p.sum()
        P = torch.rand(K, Y, generator=gen, dtype=torch.float64) + 0.02; P = P / P.sum(dim=1, keepdim=True)
        res = robust_evsi(p, P, torch.randn(J, K, generator=gen, dtype=torch.float64), ambiguity="kl", radius=rho, tol=1e-8, max_iter=1)
        lo, hi = float(res["lower"][0]), float(res["upper"][0])
        assert lo <= hi + 1e-12 and hi - lo <= 1e-2, f"seed {seed}: lo={lo}, hi={hi}"
        tight += hi - lo <= 1e-6
    assert tight >= 22, f"only {tight}/30 instances reached width <= 1e-6"


def test_kl_slsqp_oracle():
    np, minimize = pytest.importorskip("numpy"), pytest.importorskip("scipy.optimize").minimize
    close = 0
    for seed in range(8):
        gen = torch.Generator().manual_seed(1896100 + seed)
        K, J, Y = (int(torch.randint(2, hi, (1,), generator=gen).item()) for hi in (5, 4, 5))
        rho = float(0.02 + 0.38 * torch.rand(1, generator=gen, dtype=torch.float64).item())
        p = torch.rand(K, generator=gen, dtype=torch.float64) + 0.1; p = p / p.sum()
        P = torch.rand(K, Y, generator=gen, dtype=torch.float64) + 0.05; P = P / P.sum(dim=1, keepdim=True)
        U = torch.randn(J, K, generator=gen, dtype=torch.float64)
        lo = float(robust_evsi(p, P, U, ambiguity="kl", radius=rho, tol=1e-8, max_iter=1)["lower"][0])
        pn, Pn, Ln = p.numpy(), P.numpy(), (U.amax(dim=0, keepdim=True) - U).numpy()
        lp, nz = np.log(pn), Y * J

        def obj(x):
            z, eta = x[:nz].reshape(Y, J), x[nz]
            a = lp + ((z @ Ln) * Pn.T).sum(axis=0) / eta
            m = np.max(a)
            return float(eta * rho + eta * (m + np.log(np.sum(np.exp(a - m)))))

        cons = [{"type": "eq", "fun": lambda x, y=y: float(np.sum(x[y * J:(y + 1) * J]) - 1.0)} for y in range(Y)]
        bounds, rng, best_v = [(0.0, 1.0)] * nz + [(1e-6, None)], np.random.default_rng(1896200 + seed), float("inf")
        for s in range(3):
            z0 = np.full((Y, J), 1.0 / J) if s == 0 else rng.dirichlet(np.ones(J), size=Y)
            opt = minimize(obj, np.concatenate([z0.ravel(), [0.5 * (s + 1)]]), method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 400})
            if opt.success or np.all(np.isfinite(opt.x)):
                z_ok = np.clip(opt.x[:nz].reshape(Y, J), 0.0, None)
                z_ok = z_ok / np.maximum(z_ok.sum(axis=1, keepdims=True), 1e-300)
                best_v = min(best_v, obj(np.concatenate([z_ok.ravel(), [max(float(opt.x[nz]), 1e-6)]])))
        assert lo <= best_v + 1e-9, f"seed {seed}: lower={lo} > slsqp={best_v}"
        close += lo >= best_v - 1e-5
    assert close >= 6, f"only {close}/8 instances within 1e-5 of SLSQP"


def test_kl_edge_cases():
    p = torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64)
    P = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]], dtype=torch.float64)
    U = torch.tensor([[1.0, 0.2, 0.0], [0.1, 1.0, 0.4], [0.0, 0.3, 1.2]], dtype=torch.float64)
    nom_risk = float(((U.amax(dim=0, keepdim=True) - U) @ (p[:, None] * P)).amin(dim=0).sum().item())
    r0 = robust_evsi(p, P, U, ambiguity="kl", radius=0.0, tol=1e-8)
    assert abs(float(r0["lower"][0]) - nom_risk) <= 1e-12 and abs(float(r0["upper"][0]) - nom_risk) <= 1e-12
    assert int(r0["iterations"][0]) == 0 and int(r0["iterations"][1]) == 0
    r_base = robust_evsi(p, P, U, ambiguity="kl", radius=0.1, tol=1e-8, max_iter=1)
    r_zero = robust_evsi(p, torch.cat([P, torch.zeros((3, 1), dtype=torch.float64)], dim=1), U, ambiguity="kl", radius=0.1, tol=1e-8, max_iter=1)
    assert abs(float(r_zero["lower"][0]) - float(r_base["lower"][0])) <= 1e-9 and abs(float(r_zero["upper"][0]) - float(r_base["upper"][0])) <= 1e-9
    r_kl_big = robust_evsi(p, P, U, ambiguity="kl", radius=5.0, tol=1e-8, max_iter=1)
    r_tv_max = robust_evsi(p, P, U, ambiguity="tv", radius=1.0, tol=1e-8)
    assert abs(float(r_kl_big["upper"][0]) - float(r_tv_max["upper"][0])) <= 1e-6
