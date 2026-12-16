"""Tests for §280 Bayes risk E[Var(theta | D)] and greedy allocation (#1959)."""
import math
import torch
from torchoed.causal import bayes_risk_allocation, effect_bayes_risk, effect_posterior

D = torch.float64
ORACLE_280E = 0.7259885528935537763


def test_oracle_280e_chain():
    parents = torch.tensor([[False, False, False], [True, False, False], [False, True, False]])
    sigma = torch.ones(3, dtype=D)
    targets = [(), (0,), (1,)]
    for idx, expected in ((0, ORACLE_280E), (1, ORACLE_280E), (2, 1.0)):
        counts = torch.zeros(3, dtype=torch.long)
        counts[idx] = 1
        r = effect_bayes_risk(parents, sigma, 1.0, targets, counts, 0, 2, kappa=1.0, draws=200_000,
                              generator=torch.Generator().manual_seed(280 + idx))
        assert r["se"] < 2e-3
        assert abs(r["value"] - expected) <= 4.0 * r["se"]


def _post(X, pa, sigma, inv_tau2, parents, tgt=None):
    ms, cs = [torch.zeros(0, dtype=D)], [torch.zeros((0, 0), dtype=D)]
    for j in range(1, len(pa)):
        obs = [u for u in range(X.shape[0]) if tgt is None or j not in tgt[u]]
        Phi, y = X[obs][:, pa[j]], X[obs, j]
        V = torch.linalg.inv(inv_tau2 * torch.eye(len(pa[j]), dtype=D) + (Phi.T @ Phi) / (sigma[j] ** 2))
        ms.append(V @ (Phi.T @ y) / (sigma[j] ** 2)); cs.append(V)
    return effect_posterior(ms, cs, parents, 0, 3)


def test_second_estimator_oracle_and_single_draw_parity():
    parents = torch.tensor([[False, False, False, False], [True, False, False, False],
                            [True, False, False, False], [False, True, True, False]])
    sigma, tau, kappa = torch.tensor([0.8, 1.1, 0.9, 1.2], dtype=D), 0.7, 1.3
    targets, counts = [(), (0,), (1,), (2,)], torch.tensor([2, 1, 1, 0], dtype=torch.long)
    r_rb = effect_bayes_risk(parents, sigma, tau, targets, counts, 0, 3, kappa=kappa, draws=200_000,
                             generator=torch.Generator().manual_seed(1959))
    g, pa, inv_tau2, tgt, th2 = torch.Generator().manual_seed(777), [[], [0], [0], [1, 2]], 1.0 / (tau * tau), [{}, {}, {0}, {1}], []
    for _ in range(20_000):
        W = [torch.randn(len(p), dtype=D, generator=g) * tau if p else None for p in pa]
        X = torch.empty((4, 4), dtype=D)
        for u in range(4):
            for j in range(4):
                X[u, j] = torch.randn((), dtype=D, generator=g) * kappa if j in tgt[u] else (
                    torch.randn((), dtype=D, generator=g) * sigma[j] + ((X[u, pa[j]] * W[j]).sum() if pa[j] else 0.0))
        th2.append(_post(X, pa, sigma, inv_tau2, parents, tgt)["mean"] ** 2)
    th2_t = torch.tensor(th2, dtype=D)
    est2, se2 = float(2.0 * (tau ** 4) - th2_t.mean().item()), float(th2_t.std(unbiased=True).item() / math.sqrt(len(th2_t)))
    assert abs(r_rb["value"] - est2) <= 4.0 * math.hypot(r_rb["se"], se2)
    for s in range(3):
        g1, g2 = torch.Generator().manual_seed(99 + s), torch.Generator().manual_seed(99 + s)
        r2 = effect_bayes_risk(parents, sigma, tau, [()], torch.tensor([3]), 0, 3, kappa=kappa, draws=2, generator=g1)
        W = [torch.randn((2, len(p)), dtype=D, generator=g2) * tau if p else None for p in pa]
        X = torch.empty((2, 3, 4), dtype=D)
        for j in range(4):
            X[:, :, j] = torch.randn((2, 3), dtype=D, generator=g2) * sigma[j] + ((X[:, :, pa[j]] * W[j][:, None, :]).sum(-1) if pa[j] else 0.0)
        assert abs(r2["value"] - 0.5 * sum(_post(X[b], pa, sigma, inv_tau2, parents)["variance"] for b in range(2))) <= 1e-12


def test_greedy_allocation_chain():
    parents = torch.tensor([[False, False, False], [True, False, False], [False, True, False]])
    sigma, targets = torch.ones(3, dtype=D), [(), (0,), (1,)]
    steps = [bayes_risk_allocation(parents, sigma, 1.0, targets, b, 0, 2, draws=4_000, seed=0) for b in range(1, 7)]
    assert int(steps[0]["counts"][2].item()) == 0 and int(steps[0]["counts"].sum().item()) == 1
    assert int(steps[-1]["counts"].sum().item()) == 6 and len(steps[-1]["path"]) == 6
    for s0, s1 in zip(steps[:-1], steps[1:]):
        assert s1["value"] <= s0["value"] + 3.0 * math.hypot(s0["se"], s1["se"])
