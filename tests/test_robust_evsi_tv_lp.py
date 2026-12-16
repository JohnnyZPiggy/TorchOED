"""Tests for TV-ball LP solver inside robust_evsi (Issue #1883, §261)."""
import pytest
import torch

from torchoed.criteria.decision import evsi, robust_evsi, worst_case_risk
from torchoed.solvers.linear_program import _solve_lp


def test_oracle_261d_tv_tight_bracket():
    p = torch.tensor([0.6, 0.4], dtype=torch.float64)
    P = torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64)
    U = torch.eye(2, dtype=torch.float64)
    L = U.amax(dim=0, keepdim=True) - U
    res = robust_evsi(p, P, U, ambiguity="tv", radius=0.1, tol=1e-8)
    lo, hi = float(res["lower"][0]), float(res["upper"][0])
    assert lo <= 0.17 + 1e-12 and 0.17 <= hi + 1e-12
    assert hi - lo <= 1e-8
    nom_wc = float(worst_case_risk(((torch.eye(2, dtype=torch.float64) @ L) * P.T).sum(dim=0), p, ambiguity="tv", radius=0.1)["value"])
    assert abs(nom_wc - 0.17) <= 1e-15 and lo - 1e-12 <= nom_wc <= hi + 1e-12


def test_random_tv_instances_against_highs():
    np = pytest.importorskip("numpy")
    linprog = pytest.importorskip("scipy.optimize").linprog
    tight = 0
    for seed in range(30):
        gen = torch.Generator().manual_seed(18830 + seed)
        K = int(torch.randint(2, 9, (1,), generator=gen).item())
        J = int(torch.randint(2, 6, (1,), generator=gen).item())
        Y = int(torch.randint(2, 21, (1,), generator=gen).item())
        eps = float(torch.rand(1, generator=gen, dtype=torch.float64).item() * 0.45 + 0.02)
        p = torch.rand(K, generator=gen, dtype=torch.float64) + 0.1
        p = p / p.sum()
        U = torch.randn(J, K, generator=gen, dtype=torch.float64)
        L = (U.amax(dim=0, keepdim=True) - U).numpy()
        P = torch.rand(K, Y, generator=gen, dtype=torch.float64) + 0.05
        P = P / P.sum(dim=1, keepdim=True)
        res = robust_evsi(p, P, U, ambiguity="tv", radius=eps, tol=1e-8, max_iter=500)
        lo, hi = float(res["lower"][0]), float(res["upper"][0])

        pn, Pn = p.numpy(), P.numpy()
        nz = Y * J
        nv = nz + 2 + K
        c = np.zeros(nv)
        R = np.einsum("ky,ak->kya", Pn, L).reshape(K, nz)
        c[:nz] = pn @ R
        c[nz + 1] = eps
        c[nz + 2:] = pn
        A_ub = np.zeros((2 * K, nv))
        A_ub[:K, :nz] = R; A_ub[:K, nz] = -1.0; A_ub[:K, nz + 1] = -1.0
        A_ub[K:, :nz] = -R; A_ub[K:, nz] = 1.0; A_ub[K:, nz + 2:] = -np.eye(K)
        A_eq = np.zeros((Y, nv))
        for y in range(Y):
            A_eq[y, y * J:(y + 1) * J] = 1.0
        opt_v = float(linprog(c, A_ub=A_ub, b_ub=np.zeros(2 * K), A_eq=A_eq, b_eq=np.ones(Y), method="highs").fun)
        assert lo - 1e-12 <= opt_v <= hi + 1e-12
        if hi - lo <= 1e-7:
            tight += 1
    assert tight >= 28


def test_edge_cases():
    p = torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64)
    P = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]], dtype=torch.float64)
    U = torch.tensor([[1.0, 0.0, 0.5], [0.2, 1.0, 0.4]], dtype=torch.float64)
    r0 = robust_evsi(p, P, U, ambiguity="tv", radius=0.0, tol=1e-9)
    nom_regret = float(evsi(p, P, U)["regret"][0])
    assert abs(float(r0["lower"][0]) - nom_regret) <= 1e-9 and abs(float(r0["upper"][0]) - nom_regret) <= 1e-9

    rk1 = robust_evsi(torch.tensor([1.0], dtype=torch.float64), torch.tensor([[0.4, 0.6]], dtype=torch.float64),
                      torch.tensor([[2.0], [1.0]], dtype=torch.float64), ambiguity="tv", radius=0.2)
    assert abs(float(rk1["lower"][0])) <= 1e-8 and abs(float(rk1["upper"][0])) <= 1e-8

    rj1 = robust_evsi(p, P, torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64), ambiguity="tv", radius=0.2)
    assert abs(float(rj1["lower"][0])) <= 1e-12 and abs(float(rj1["upper"][0])) <= 1e-12


def test_solve_lp_known_vertex():
    c = torch.tensor([-3.0, -2.0, 0.0, 0.0], dtype=torch.float64)
    A = torch.tensor([[1.0, 1.0, 1.0, 0.0], [2.0, 1.0, 0.0, 1.0]], dtype=torch.float64)
    b = torch.tensor([4.0, 6.0], dtype=torch.float64)
    x, y, it = _solve_lp(c, A, b, 0, 1)
    assert it < 60
    torch.testing.assert_close(x, torch.tensor([2.0, 2.0, 0.0, 0.0], dtype=torch.float64), rtol=0, atol=1e-8)
    torch.testing.assert_close(y, torch.tensor([-1.0, -1.0], dtype=torch.float64), rtol=0, atol=1e-8)


def test_large_repeated_pair_tv_lp():
    gen = torch.Generator().manual_seed(18839)
    K, J, Y1 = 10, 10, 121
    p = torch.rand(K, generator=gen, dtype=torch.float64) + 0.1
    p = p / p.sum()
    U = torch.randn(J, K, generator=gen, dtype=torch.float64)
    P = torch.rand(K, Y1, generator=gen, dtype=torch.float64) + 0.05
    P = P / P.sum(dim=1, keepdim=True)
    P2 = (P[:, :, None] * P[:, None, :]).reshape(K, Y1 * Y1)
    res = robust_evsi(p, P2, U, ambiguity="tv", radius=0.1, tol=1e-8, max_iter=1)
    lo, hi = float(res["lower"][0]), float(res["upper"][0])
    assert lo <= hi and hi - lo <= 1e-6


def test_p13_c1_d2_rep2_tv_lp_tight_without_mirror():
    import importlib.util
    from pathlib import Path
    from torchoed.criteria.decision import _repeat_likelihood

    spec = importlib.util.spec_from_file_location("p13_cases", Path(__file__).resolve().parents[1] / "benchmarks" / "p13" / "cases.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, _, prior, utility, liks, _ = next(mod.cases())
    P2 = _repeat_likelihood(liks[2], 2)
    for eps in (0.05, 0.1):
        res = robust_evsi(prior, P2, utility, ambiguity="tv", radius=eps, tol=1e-7, max_iter=1)
        lo, hi = float(res["lower"][0]), float(res["upper"][0])
        assert lo <= hi and hi - lo <= 1e-7
