"""Tests for §261 robust worst-case risk (`worst_case_risk`) and `robust_evsi`."""

import itertools
import pytest
import torch

from torchoed.criteria.decision import robust_evsi, worst_case_risk


def test_oracle_261_d():
    p = torch.tensor([0.6, 0.4], dtype=torch.float64)
    P = torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64)
    U = torch.eye(2, dtype=torch.float64)
    L = U.amax(dim=0, keepdim=True) - U
    wc_tv = worst_case_risk(torch.tensor([0.2, 0.1], dtype=torch.float64), p, ambiguity="tv", radius=0.1)
    assert abs(float(wc_tv["value"]) - 0.17) <= 1e-15
    torch.testing.assert_close(wc_tv["prior"], torch.tensor([0.7, 0.3], dtype=torch.float64), rtol=0, atol=1e-15)
    det_vals = []
    for a0, a1 in itertools.product((0, 1), repeat=2):
        z = torch.zeros((2, 2), dtype=torch.float64); z[0, a0] = 1.0; z[1, a1] = 1.0
        det_vals.append(float(worst_case_risk(((z @ L) * P.T).sum(dim=0), p, ambiguity="tv", radius=0.1)["value"]))
    torch.testing.assert_close(torch.tensor(sorted(det_vals), dtype=torch.float64), torch.tensor([0.17, 0.5, 0.7, 0.85], dtype=torch.float64), rtol=0, atol=1e-15)
    wc_kl = worst_case_risk(torch.tensor([0.2, 0.1], dtype=torch.float64), p, ambiguity="kl", radius=0.05)
    assert abs(float(wc_kl["value"]) - 0.17502064930852478) <= 1e-12 and abs(float(wc_kl["prior"][0]) - 0.7502064930852478) <= 1e-12
    r_tv = robust_evsi(p, P, U, ambiguity="tv", radius=0.1, tol=1e-8)
    assert float(r_tv["lower"][0]) <= 0.17 + 1e-12 and 0.17 <= float(r_tv["upper"][0]) + 1e-12 and float(r_tv["upper"][0] - r_tv["lower"][0]) <= 1e-8
    r_kl = robust_evsi(p, P, U, ambiguity="kl", radius=0.05, tol=1e-8)
    ref_kl = 0.17502064930852478
    assert float(r_kl["lower"][0]) <= ref_kl + 1e-12 and ref_kl <= float(r_kl["upper"][0]) + 1e-12 and float(r_kl["upper"][0] - r_kl["lower"][0]) <= 1e-8


def test_tv_exact_lp_oracle():
    np, linprog = pytest.importorskip("numpy"), pytest.importorskip("scipy.optimize").linprog
    for seed in range(20):
        gen = torch.Generator().manual_seed(2610 + seed)
        K, J, Y = int(torch.randint(2, 5, (1,), generator=gen).item()), int(torch.randint(2, 4, (1,), generator=gen).item()), int(torch.randint(2, 4, (1,), generator=gen).item())
        eps = 0.05 if seed % 2 == 0 else 0.2
        p = torch.rand(K, generator=gen, dtype=torch.float64) + 0.1; p = p / p.sum()
        U = torch.randn(J, K, generator=gen, dtype=torch.float64)
        L = (U.amax(dim=0, keepdim=True) - U).numpy()
        liks = [((q := torch.rand(K, Y, generator=gen, dtype=torch.float64) + 0.05) / q.sum(dim=1, keepdim=True)) for _ in range(2)]
        res = robust_evsi(p, liks, U, ambiguity="tv", radius=eps, tol=1e-6, max_iter=5000)
        assert bool((res["gross_lower"] >= -2e-6).all())  # lower bound may undershoot 0 by the solve tolerance (tol=1e-6)
        pn = p.numpy()
        def tv_lp(Pn):
            Yn = Pn.shape[1]; n_z = Yn * J; n_v = n_z + 2 + 2 * K
            c = np.zeros(n_v); c[n_z] = 1.0; c[n_z + 1:n_z + 1 + K] = pn; c[n_z + 1 + K:n_z + 1 + 2 * K] = -pn; c[-1] = 2.0 * eps
            A_ub, b_ub = [], []
            for k in range(K):
                row = np.zeros(n_v)
                for y in range(Yn):
                    row[y * J:(y + 1) * J] = Pn[k, y] * L[:, k]
                row[n_z] = -1.0; row[n_z + 1 + k] = -1.0; row[n_z + 1 + K + k] = 1.0
                A_ub.append(row); b_ub.append(0.0)
                r2 = np.zeros(n_v); r2[n_z + 1 + k] = 1.0; r2[n_z + 1 + K + k] = 1.0; r2[-1] = -1.0
                A_ub.append(r2); b_ub.append(0.0)
            A_eq = np.zeros((Yn, n_v))
            for y in range(Yn):
                A_eq[y, y * J:(y + 1) * J] = 1.0
            return float(linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(Yn), bounds=[(0.0, None)] * n_z + [(None, None)] + [(0.0, None)] * (2 * K + 1), method="highs").fun)
        for d_i, P in enumerate(liks):
            v_lp = tv_lp(P.numpy()); assert float(res["lower"][d_i]) - 1e-9 <= v_lp <= float(res["upper"][d_i]) + 1e-9
        v_no = tv_lp(np.ones((K, 1))); assert float(res["lower_no"]) - 1e-9 <= v_no <= float(res["upper_no"]) + 1e-9
        r = torch.randn(K, generator=gen, dtype=torch.float64)
        A_ub = np.vstack([np.hstack([np.eye(K), -np.eye(K)]), np.hstack([-np.eye(K), -np.eye(K)]), np.hstack([np.zeros((1, K)), np.ones((1, K))])])
        lp_r = linprog(np.concatenate([-r.numpy(), np.zeros(K)]), A_ub=A_ub, b_ub=np.concatenate([pn, -pn, [2.0 * eps]]),
                       A_eq=np.hstack([np.ones((1, K)), np.zeros((1, K))]), b_eq=[1.0], bounds=[(0.0, None)] * (2 * K), method="highs")
        assert abs(float(worst_case_risk(r, p, ambiguity="tv", radius=eps)["value"]) - (-float(lp_r.fun))) <= 1e-12


def test_randomized_robust_rule_beats_deterministic():
    res = robust_evsi(torch.tensor([0.5, 0.5], dtype=torch.float64), torch.ones((2, 1), dtype=torch.float64),
                      torch.eye(2, dtype=torch.float64), ambiguity="tv", radius=0.1, tol=1e-8)
    assert float(res["lower_no"]) <= 0.5 + 1e-12 and 0.5 <= float(res["upper_no"]) + 1e-12 and float(res["upper_no"]) < 0.51
