"""Tests for certified §334 (j) worst-case-difference bracket robust_risk_difference (#2528)."""
import itertools
import random

import pytest
import torch

from torchoed.criteria.decision import robust_risk_difference


def _t1_data():
    prior = torch.tensor([0.6, 0.4], dtype=torch.float64)
    utility = -torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    lik_d = torch.tensor([[0.75, 0.25], [0.25, 0.75]], dtype=torch.float64)
    lik_e = torch.ones((2, 1), dtype=torch.float64)
    return prior, lik_d, lik_e, utility


def test_robust_risk_difference_two_state_exact():
    prior, lik_d, lik_e, utility = _t1_data()
    for eps, w_ex, m_ex in ((0.0, -0.15, -0.15), (0.1, -0.05, -0.25), (0.3, 0.0, -0.25)):
        res = robust_risk_difference(prior, lik_d, lik_e, utility, ambiguity="tv", radius=eps)
        lo, hi = float(res["lower"]), float(res["upper"])
        vlo, vhi = float(res["value_lower"]), float(res["value_upper"])
        assert int(res["rules"]) == 2
        assert lo - 1e-9 <= w_ex <= hi + 1e-9 and hi - lo <= 1e-7
        assert vlo - 1e-9 <= m_ex <= vhi + 1e-9 and vhi - vlo <= 1e-7
        res_c = robust_risk_difference(prior, lik_d, lik_e, utility, ambiguity="tv", radius=eps, cost_d=0.02)
        for k in ("lower", "upper", "value_lower", "value_upper"):
            assert abs(float(res_c[k]) - float(res[k]) - 0.02) <= 1e-12


def _rand_lik(rng: random.Random, K: int, Y: int):
    rows = []
    for _ in range(K):
        while (s := sum(r := [rng.randint(0, 9) for _ in range(Y)])) == 0:
            pass
        rows.append([x / s for x in r])
    return rows


def _rand_instance(rng: random.Random, K: int):
    L = [[0.0 if a == k else float(rng.randint(1, 9)) for k in range(K)] for a in range(K)]
    p_raw = [rng.randint(1, 9) for _ in range(K)]
    p = [x / sum(p_raw) for x in p_raw]
    P1, P2 = _rand_lik(rng, K, rng.choice((1, 2, 3))), _rand_lik(rng, K, rng.choice((1, 2, 3)))
    return L, p, P1, P2, rng.randint(0, 10) / 100.0, rng.randint(0, 10) / 100.0


def _lp_w(np, linprog, L, p, P1, P2, c1, c2, eps):
    K, Y1 = P1.shape
    nv, n_ub = 2 * K + Y1, 2 * K + 1 + K * Y1
    A_ub, b_ub = np.zeros((n_ub, nv)), np.zeros(n_ub)
    for k in range(K):
        A_ub[k, k], A_ub[k, K + k], b_ub[k] = 1.0, -1.0, p[k]
        A_ub[K + k, k], A_ub[K + k, K + k], b_ub[K + k] = -1.0, -1.0, -p[k]
    A_ub[2 * K, K:2 * K], b_ub[2 * K] = 1.0, 2.0 * eps
    row = 2 * K + 1
    for y in range(Y1):
        for a in range(K):
            A_ub[row, :K], A_ub[row, 2 * K + y] = -(L[a, :] * P1[:, y]), 1.0
            row += 1
    A_eq = np.zeros((1, nv))
    A_eq[0, :K] = 1.0
    bnds = [(0.0, 1.0)] * (2 * K) + [(0.0, None)] * Y1
    W = -float("inf")
    for rho in itertools.product(range(K), repeat=P2.shape[1]):
        c_obj = np.zeros(nv)
        c_obj[:K] = sum(L[a, :] * P2[:, y] for y, a in enumerate(rho))
        c_obj[2 * K:] = -1.0
        rw = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.array([1.0]), bounds=bnds, method="highs")
        assert rw.status == 0
        W = max(W, float(-rw.fun) + c1 - c2)
    return W


def test_robust_risk_difference_k3_lp_oracle():
    scipy_opt = pytest.importorskip("scipy.optimize")
    np = pytest.importorskip("numpy")
    for i in range(3):
        L, p, P1, P2, c1, c2 = _rand_instance(random.Random(34400 + i), 3)
        L_np, p_np, P1_np, P2_np = map(np.asarray, (L, p, P1, P2))
        prior = torch.tensor(p, dtype=torch.float64)
        lik_d, lik_e = torch.tensor(P1, dtype=torch.float64), torch.tensor(P2, dtype=torch.float64)
        utility = -torch.tensor(L, dtype=torch.float64)
        for eps in (0.0, 0.2, 0.6):
            w_ref = _lp_w(np, scipy_opt.linprog, L_np, p_np, P1_np, P2_np, c1, c2, eps)
            res = robust_risk_difference(prior, lik_d, lik_e, utility, ambiguity="tv", radius=eps, cost_d=c1, cost_e=c2)
            lo, hi = float(res["lower"]), float(res["upper"])
            vlo, vhi = float(res["value_lower"]), float(res["value_upper"])
            assert lo - 1e-7 <= w_ref <= hi + 1e-7 and hi - lo <= 1e-6
            assert vhi >= vlo and vlo <= hi + 1e-9


def test_robust_risk_difference_kl_smoke():
    prior, lik_d, lik_e, utility = _t1_data()
    res = robust_risk_difference(prior, lik_d, lik_e, utility, ambiguity="kl", radius=0.05)
    lo, hi = float(res["lower"]), float(res["upper"])
    assert lo <= hi and hi - lo <= 1e-6
    assert hi >= float(res["value_lower"]) - 1e-7
