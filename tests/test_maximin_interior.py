"""Tests for maximin_design(method='interior') (Issue #1881)."""
import math
import pytest
import torch

from torchoed import maximin_certificate, maximin_design


def _exp_decay_features(b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    e = torch.exp(-b[:, None] * x[None, :])
    return torch.stack([e, -x[None, :] * e], dim=-1)


def _q4_features(m_grid: int = 51) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.cat([torch.linspace(0.0, 1.0, m_grid, dtype=torch.float64),
                   torch.tensor([0.232088419035683], dtype=torch.float64)])
    b = torch.cat([torch.exp(torch.linspace(0.0, math.log(5.0), 60, dtype=torch.float64)),
                   torch.tensor([2.432731769632275], dtype=torch.float64)])
    return _exp_decay_features(b, x), x


def test_published_q4_instance():
    F, _ = _q4_features(51)
    res = maximin_design(F, "D", tol=1e-9, method="interior")
    assert res["reason"] == "certified" and res["temperature"] == 0.0
    assert res["ratio_bound"] >= 1.0 - 1e-9
    assert abs(res["worst_efficiency_lower"] - 0.78754192387) < 1e-8
    w = res["weights"]
    assert torch.all(w >= 0.0) and abs(float(w.sum()) - 1.0) < 1e-12
    expected = {0: 0.4573338, 11: 0.0008050, 50: 0.1974177, 51: 0.3444435}
    for idx, val in expected.items():
        assert abs(float(w[idx]) - val) < 1e-5
    assert float(w[[i for i in range(w.numel()) if i not in expected]].max()) < 1e-6


def test_certificate_independence_and_continuum():
    F_q4, _ = _q4_features(51)
    res = maximin_design(F_q4, "D", tol=1e-9, method="interior")
    cert = maximin_certificate(F_q4, res["weights"], "D", lam=res["lam"])
    assert abs(cert["ratio_bound"] - res["ratio_bound"]) < 1e-12
    assert abs(cert["worst_efficiency_lower"] - res["worst_efficiency_lower"]) < 1e-12

    x = torch.cat([torch.linspace(0.0, 1.0, 201, dtype=torch.float64),
                   torch.tensor([0.232088419035683, 1.0 / 2.432731769632275], dtype=torch.float64)]).unique()
    b = torch.cat([torch.exp(torch.linspace(0.0, math.log(5.0), 60, dtype=torch.float64)),
                   torch.tensor([2.432731769632275], dtype=torch.float64)]).unique()
    w = maximin_design(_exp_decay_features(b, x), "D", tol=1e-8, method="interior")["weights"]
    supp = w > 1e-6
    ws, xs = w[supp] / w[supp].sum(), x[supp]
    b_fine = torch.linspace(1.0, 5.0, 100_000, dtype=torch.float64)
    e2 = torch.exp(-2.0 * b_fine[:, None] * xs[None, :])
    det_m = (e2 @ ws) * (e2 @ (ws * xs * xs)) - (e2 @ (ws * xs)) ** 2
    eff = torch.sqrt(det_m / (math.exp(-2.0) / (4.0 * b_fine * b_fine)))
    assert float(eff.min()) >= 0.787540


def test_agreement_against_scipy_slsqp():
    opt = pytest.importorskip("scipy.optimize")
    np = pytest.importorskip("numpy")
    for K, m, p, seed, dup in [(5, 18, 2, 101, False), (8, 30, 3, 202, False), (10, 40, 4, 303, False), (6, 20, 3, 404, True)]:
        F = torch.randn(K, m, p, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        if dup:
            F[:, 1], F[1] = F[:, 0].clone(), F[0].clone()
        res = maximin_design(F, "D", tol=1e-7, method="interior")
        local = maximin_certificate(F, res["weights"], "D", lam=res["lam"])["local_values"].numpy()
        F_np = F.numpy()

        def phi_grad(w_np):
            M = np.einsum("kmi,km,kmj->kij", F_np, np.broadcast_to(w_np, (K, m)), F_np)
            vals, grads = np.empty(K), np.empty((K, m))
            for k in range(K):
                L = np.linalg.cholesky(M[k] + 1e-15 * np.eye(p))
                vals[k] = (2.0 * np.log(np.diag(L)).sum() - local[k]) / p
                Z = np.linalg.solve(L, F_np[k].T)
                grads[k] = (Z * Z).sum(axis=0) / p
            return vals, grads

        cons = [{"type": "eq", "fun": lambda x: x[:m].sum() - 1.0, "jac": lambda x: np.concatenate([np.ones(m), [0.0]])}]
        for k in range(K):
            cons.append({
                "type": "ineq",
                "fun": lambda x, k=k: phi_grad(np.maximum(x[:m], 1e-15))[0][k] - x[m],
                "jac": lambda x, k=k: np.concatenate([phi_grad(np.maximum(x[:m], 1e-15))[1][k], [-1.0]]),
            })
        sol = opt.minimize(
            lambda x: -x[m], np.concatenate([np.full(m, 1.0 / m), [-10.0]]),
            jac=lambda x: np.concatenate([np.zeros(m), [-1.0]]), method="SLSQP",
            bounds=[(0.0, 1.0)] * m + [(None, None)], constraints=cons, options={"ftol": 1e-10, "maxiter": 200},
        )
        assert res["worst_efficiency_lower"] >= math.exp(float(sol.x[m])) - 1e-6


def test_contract():
    F = torch.randn(4, 15, 3, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    with pytest.raises(ValueError):
        maximin_design(F, "A", method="interior")
    with pytest.raises(ValueError):
        maximin_design(F, "D", initial_weights=torch.full((15,), 1.0 / 15.0, dtype=torch.float64), method="interior")
    res = maximin_design(F, "D", tol=1e-12, max_iter=2, method="interior")
    assert res["reason"] == "max_iter" and 0.0 < res["ratio_bound"] < 1.0
