"""Tests for A-optimal sensor placement and rounding (§214)."""

import itertools
import torch

from torchoed.solvers.sensor import _a_binary_state, _a_swap_values, sensor_a_placement


def _dense_phi(U: torch.Tensor, L: torch.Tensor, w: torch.Tensor, sigma: float) -> float:
    n = U.shape[0]
    a_mat = torch.eye(n, dtype=torch.float64) + (U * w[None, :]) @ U.T / (sigma * sigma)
    return float(torch.diagonal(L @ torch.linalg.solve(a_mat, L)).sum())


def test_section_214_oracle() -> None:
    gam = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    L = torch.sqrt(gam)
    G = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64)
    U = L @ G.T
    res = sensor_a_placement(U.T @ U, U.T @ gam @ U, float(torch.trace(gam)), 2, sigma=1.0)
    assert res["subset"].tolist() == [1, 2]
    assert abs(float(res["binary_value"]) - 29.0 / 12.0) <= 1e-12
    assert abs(float(res["greedy_value"]) - 29.0 / 12.0) <= 1e-12
    assert abs(float(res["value"]) - 50.0 / 23.0) <= 1e-8
    torch.testing.assert_close(res["weights"], torch.tensor([3.0 / 20.0, 13.0 / 20.0, 49.0 / 60.0, 23.0 / 60.0], dtype=torch.float64), atol=1e-4, rtol=0.0)
    assert float(res["gap"]) <= 1e-8 * max(1.0, float(res["value"]))
    assert float(res["loss_bound"]) >= 67.0 / 276.0 - 1e-8


def test_dense_oracle_and_exhaustive() -> None:
    gen = torch.Generator().manual_seed(214)
    for idx in range(20):
        n = 6 + (idx % 10)
        m = 6 + (idx % 7)
        k = 2 + (idx % 3)
        sigma = (0.5, 1.0, 2.0)[idx % 3]
        raw = torch.randn((n, n), generator=gen, dtype=torch.float64)
        gam = (raw @ raw.T) / n + 0.2 * torch.eye(n, dtype=torch.float64)
        ev, vec = torch.linalg.eigh(gam)
        L = (vec * ev.sqrt()) @ vec.T
        G = torch.randn((m, n), generator=gen, dtype=torch.float64)
        U = L @ G.T
        res = sensor_a_placement(U.T @ U, U.T @ gam @ U, float(torch.trace(gam)), k, sigma=sigma, tol=1e-4, max_iter=150)
        w = res["weights"]
        assert isinstance(w, torch.Tensor)
        phi_dense = _dense_phi(U, L, w, sigma)
        assert abs(float(res["value"]) - phi_dense) / max(1.0, phi_dense) <= 1e-10
        best_bin = float("inf")
        for comb in itertools.combinations(range(m), k):
            wb = torch.zeros(m, dtype=torch.float64)
            wb[list(comb)] = 1.0
            best_bin = min(best_bin, _dense_phi(U, L, wb, sigma))
        assert float(res["lower"]) <= best_bin + 1e-10
        assert float(res["binary_value"]) >= best_bin - 1e-10
        assert float(res["binary_value"]) - best_bin <= float(res["loss"]) + 1e-10
        sel: list[int] = []
        for _ in range(k):
            best_j, best_v = -1, float("inf")
            for j in range(m):
                if j in sel:
                    continue
                wb = torch.zeros(m, dtype=torch.float64)
                wb[sel + [j]] = 1.0
                v = _dense_phi(U, L, wb, sigma)
                if v < best_v:
                    best_j, best_v = j, v
            sel.append(best_j)
        wb = torch.zeros(m, dtype=torch.float64)
        wb[sel] = 1.0
        assert abs(float(res["greedy_value"]) - _dense_phi(U, L, wb, sigma)) <= 1e-10


def test_swap_formulas() -> None:
    gen = torch.Generator().manual_seed(21499)
    for idx in range(3):
        n, m, k, sigma = 12, 8, 3, (0.5, 1.0, 2.0)[idx]
        raw = torch.randn((n, n), generator=gen, dtype=torch.float64)
        gam = (raw @ raw.T) / n + 0.3 * torch.eye(n, dtype=torch.float64)
        ev, vec = torch.linalg.eigh(gam)
        L = (vec * ev.sqrt()) @ vec.T
        U = L @ torch.randn((m, n), generator=gen, dtype=torch.float64).T
        K, K2, tg, t = U.T @ U, U.T @ gam @ U, float(torch.trace(gam)), 1.0 / (sigma * sigma)
        S = torch.tensor([0, 2, 5], dtype=torch.int64)
        comp = torch.tensor([1, 3, 4, 6, 7], dtype=torch.int64)
        phi, P, C = _a_binary_state(K, K2, tg, t, S)
        cand = _a_swap_values(P, C, phi, S, comp, t)
        for ii in range(k):
            for jj in range(m - k):
                wb = torch.zeros(m, dtype=torch.float64)
                s_new = S.clone()
                s_new[ii] = comp[jj]
                wb[s_new] = 1.0
                ref = _dense_phi(U, L, wb, sigma)
                assert abs(float(cand[ii, jj]) - ref) / max(1.0, ref) <= 1e-8


def test_tiny_sigma_swap_fallback() -> None:
    for seed, n, m, k, sigma in ((17, 12, 10, 4, 1e-4), (1003, 11, 9, 4, 1e-6)):
        gen = torch.Generator().manual_seed(seed)
        raw = torch.randn((n, n), generator=gen, dtype=torch.float64)
        gam = (raw @ raw.T) / n + 0.1 * torch.eye(n, dtype=torch.float64)
        ev, vec = torch.linalg.eigh(gam)
        L = (vec * ev.sqrt()) @ vec.T
        U = L @ torch.randn((m, n), generator=gen, dtype=torch.float64).T
        K, K2, tg, s2 = U.T @ U, U.T @ gam @ U, float(torch.trace(gam)), sigma * sigma
        eye_k = torch.eye(k, dtype=torch.float64)
        phi_s = lambda idx: tg - float(torch.trace(torch.linalg.solve(s2 * eye_k + K[idx][:, idx], K2[idx][:, idx])))
        res = sensor_a_placement(K, K2, tg, k, sigma=sigma, tol=1e-4, max_iter=150)
        best_bin = min(phi_s(list(c)) for c in itertools.combinations(range(m), k))
        sub_list = res["subset"].tolist()
        ret_val = phi_s(sub_list)
        assert abs(float(res["binary_value"]) - ret_val) / ret_val <= 1e-8
        assert ret_val - best_bin <= float(res["loss"]) + 1e-8 * ret_val
        comp_list = [j for j in range(m) if j not in sub_list]
        best_1swap = min(
            phi_s([j if idx == pos else v for pos, v in enumerate(sub_list)])
            for idx in range(k)
            for j in comp_list
        )
        assert abs(ret_val - best_bin) / best_bin <= 1e-8 or ret_val <= best_1swap * (1.0 + 1e-8)
