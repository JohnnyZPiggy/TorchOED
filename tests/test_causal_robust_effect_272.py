"""Tests for §272 worst-case causal-effect allocation and exact posterior variance (#1902)."""
import pytest, torch
from torchoed.causal import (
    effect_posterior, robust_effect_allocation, scm_parent_covariances, total_effect_gradient,
)

D = torch.float64


def _chain_scenario(w21: float, w32: float, targets, sigma, s: float):
    B = torch.tensor([[0.0, 0.0, 0.0], [w21, 0.0, 0.0], [0.0, w32, 0.0]], dtype=D)
    parents = torch.tensor([[False, False, False], [True, False, False], [False, True, False]])
    return scm_parent_covariances(B, parents, targets, sigma, s=s), total_effect_gradient(B, parents, 0, 2)[1]


def test_oracle_272e_chain_and_posterior():
    targets = [(), (0,), (1,), (2,)]
    sigma = torch.ones(3, dtype=D)
    sc1 = [_chain_scenario(1.0, 1.0, targets, sigma, 1.0), _chain_scenario(2.0, 0.5, targets, sigma, 1.0)]
    r1 = robust_effect_allocation(sc1, targets, 10, sigma, tau=1.0, tol=1e-7)
    assert r1["converged"] and abs(r1["ratio"] - 1.0) <= 1e-6
    assert abs(float(r1["optimal_values"][0]) - 32.0 / 231.0) <= 1e-6
    assert abs(float(r1["optimal_values"][1]) - 227.0 / 2244.0) <= 1e-6

    sc9 = [_chain_scenario(0.5, 1.0, targets, sigma, 3.0), _chain_scenario(0.5, 0.25, targets, sigma, 3.0)]
    r9 = robust_effect_allocation(sc9, targets, 10, sigma, tau=1.0, tol=1e-8)
    assert r9["converged"] and abs(r9["ratio"] - 1.109745611816709) <= 1e-6
    assert abs(float(r9["optimal_values"][0]) - 0.018422245874469936) <= 1e-6 and abs(float(r9["optimal_values"][1]) - 0.005344421729272540) <= 1e-6
    assert abs(float(r9["weights"][1]) - 0.7066333296110899) <= 1e-4 and abs(float(r9["multipliers"][0]) - 0.48347299748539715) <= 1e-4

    parents = torch.tensor([[False, False, False], [True, False, False], [False, True, False]])
    means = [torch.zeros(0, dtype=D), torch.tensor([1.0], dtype=D), torch.tensor([1.0], dtype=D)]
    covs = [torch.zeros((0, 0), dtype=D), torch.tensor([[1.0 / 11.0]], dtype=D), torch.tensor([[1.0 / 21.0]], dtype=D)]
    post = effect_posterior(means, covs, parents, 0, 2)
    assert abs(post["mean"] - 1.0) <= 1e-14 and abs(post["variance"] - 1.0 / 7.0) <= 1e-14


def test_random_dags_against_scipy_slsqp_oracle():
    opt = pytest.importorskip("scipy.optimize")
    np = pytest.importorskip("numpy")
    converged_n = 0
    for seed in range(10):
        g = torch.Generator().manual_seed(1902 + seed)
        q, L = 3 + (seed % 2), 2 + (seed % 3)
        parents = torch.tril(torch.ones((q, q), dtype=torch.bool), diagonal=-1)
        targets = [()] + [(j,) for j in range(q)]
        sigma = 0.5 + torch.rand(q, generator=g, dtype=D)
        scenarios = []
        for _ in range(L):
            B = torch.zeros((q, q), dtype=D)
            B[parents] = 0.4 + 0.8 * torch.rand(int(parents.sum()), generator=g, dtype=D)
            scenarios.append((scm_parent_covariances(B, parents, targets, sigma, s=2.0), total_effect_gradient(B, parents, 0, q - 1)[1]))
        res = robust_effect_allocation(scenarios, targets, 10, sigma, tau=1.0, tol=1e-7)
        converged_n += int(res["converged"])
        v_opt = res["optimal_values"].numpy()
        K = len(targets)

        def _vals(xi_np):
            out = np.empty(L)
            for s, (moms, cs) in enumerate(scenarios):
                tot = 0.0
                for j in range(q):
                    pj = int(moms[0][j].shape[0])
                    if pj:
                        H = np.eye(pj) + sum(xi_np[t] * (10.0 / float(sigma[j].item() ** 2)) * moms[t][j].numpy() for t, T in enumerate(targets) if j not in T)
                        cj = cs[j].numpy()
                        tot += float(cj @ np.linalg.solve(H, cj))
                out[s] = tot / v_opt[s]
            return out
        cons = [{"type": "eq", "fun": lambda x: x[:K].sum() - 1.0}] + [{"type": "ineq", "fun": lambda x, s=s: x[K] - _vals(np.maximum(x[:K], 0.0))[s]} for s in range(L)]
        sol = opt.minimize(lambda x: x[K], np.concatenate([np.full(K, 1.0 / K), [2.0]]),
                           method="SLSQP", bounds=[(0.0, 1.0)] * K + [(0.0, None)], constraints=cons, options={"ftol": 1e-12, "maxiter": 300})
        ref = float(sol.x[K])
        assert res["lower"] - 1e-7 <= ref <= res["ratio"] + 1e-7
    assert converged_n >= 9


def test_diamond_posterior_and_validation():
    parents = torch.tensor([[False, False, False, False], [True, False, False, False],
                            [True, False, False, False], [False, True, True, False]])
    m1, m2, m3 = 0.7, -0.4, torch.tensor([1.2, 0.5], dtype=D)
    v1, v2, V3 = 0.09, 0.16, torch.tensor([[0.25, -0.06], [-0.06, 0.36]], dtype=D)
    means = [torch.zeros(0, dtype=D), torch.tensor([m1], dtype=D), torch.tensor([m2], dtype=D), m3]
    covs = [torch.zeros((0, 0), dtype=D), torch.tensor([[v1]], dtype=D), torch.tensor([[v2]], dtype=D), V3]
    post = effect_posterior(means, covs, parents, 0, 3)
    B_hat = torch.zeros((4, 4), dtype=D)
    B_hat[1, 0], B_hat[2, 0], B_hat[3, 1], B_hat[3, 2] = m1, m2, float(m3[0]), float(m3[1])
    mean_ref = float(total_effect_gradient(B_hat, parents, 0, 3)[0])
    e2_ref = ((m1 * m1 + v1) * (m3[0].item() ** 2 + V3[0, 0].item())
              + (m2 * m2 + v2) * (m3[1].item() ** 2 + V3[1, 1].item())
              + 2.0 * m1 * m2 * (m3[0].item() * m3[1].item() + V3[0, 1].item()))
    assert abs(post["mean"] - mean_ref) <= 1e-12 and abs(post["variance"] - (e2_ref - mean_ref * mean_ref)) <= 1e-12
    assert effect_posterior(means, covs, parents, 3, 0) == {"mean": 0.0, "variance": 0.0}
    with pytest.raises(ValueError):
        effect_posterior(means, covs, parents, 1, 1)
    with pytest.raises(ValueError, match="degenerate linearization"):
        robust_effect_allocation([(_chain_scenario(0.0, 0.0, [()], torch.ones(3, dtype=D), 1.0))], [()], 10, torch.ones(3, dtype=D))


def test_true_minimax_ratio_above_one_against_slsqp():
    opt, np = pytest.importorskip("scipy.optimize"), pytest.importorskip("numpy")
    targets, sigma = [(), (0,), (1,), (2,)], torch.ones(3, dtype=D)
    scenarios = [_chain_scenario(0.5, 1.2, targets, sigma, 3.0), _chain_scenario(0.4, 0.2, targets, sigma, 3.0)]
    res = robust_effect_allocation(scenarios, targets, 10, sigma, tau=1.0, tol=1e-8)
    assert res["converged"] and res["ratio"] >= 1.0 + 1e-3
    v_opt, K = res["optimal_values"].numpy(), len(targets)
    def _vals(xi_np):
        return np.array([sum(float(cs[j].numpy() @ np.linalg.solve(
            np.eye(int(moms[0][j].shape[0])) + sum(xi_np[t] * 10.0 * moms[t][j].numpy() for t, T in enumerate(targets) if j not in T),
            cs[j].numpy())) for j in range(3) if int(moms[0][j].shape[0])) / v_opt[s] for s, (moms, cs) in enumerate(scenarios)])
    cons = [{"type": "eq", "fun": lambda x: x[:K].sum() - 1.0}] + [{"type": "ineq", "fun": lambda x, s=s: x[K] - _vals(np.maximum(x[:K], 0.0))[s]} for s in range(2)]
    sol = opt.minimize(lambda x: x[K], np.concatenate([np.full(K, 1.0 / K), [2.0]]),
                       method="SLSQP", bounds=[(0.0, 1.0)] * K + [(0.0, None)], constraints=cons, options={"ftol": 1e-12, "maxiter": 300})
    assert abs(res["ratio"] - float(sol.x[K])) <= 1e-6
