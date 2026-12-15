"""Tests for §265 causal OED (P16 W93, #1824)."""

import math

import torch

from torchoed.causal import _build_node_blocks, _eval_allocation, intervention_allocation, scm_parent_covariances


def test_oracle_265d() -> None:
    targets, sigma, z0 = [(), (0,), (1,), (2,)], torch.ones(3, dtype=torch.float64), torch.zeros((0, 0), dtype=torch.float64)
    moments = [[z0, torch.tensor([[m2]], dtype=torch.float64), torch.tensor([[m3]], dtype=torch.float64)]
               for m2, m3 in ((1.0, 2.0), (1.0, 2.0), (1.0, 1.0), (1.0, 2.0))]
    res = intervention_allocation(moments, targets, 10, sigma, tau=1.0, tol=1e-12)
    assert abs(res["value"] - math.log(231.0)) <= 1e-12 and res["gap"] <= 1e-10 and res["converged"] is True
    assert float((res["weights"][2] + res["weights"][3]).item()) <= 1e-9

    blocks, _ = _build_node_blocks(moments, targets, 10, sigma)
    _, g_corner, gap_corner = _eval_allocation(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64), blocks, 1.0)
    assert torch.allclose(g_corner, torch.tensor([430.0, 430.0, 110.0, 210.0], dtype=torch.float64) / 231.0, atol=1e-14, rtol=0.0)
    assert abs(gap_corner) <= 1e-14


def test_scm_parent_covariances() -> None:
    a, b, s = 0.7, -1.3, 1.5
    parents = torch.tensor([[False, False, False], [True, False, False], [False, True, False]])
    B = torch.tensor([[0.0, 0.0, 0.0], [a, 0.0, 0.0], [0.0, b, 0.0]], dtype=torch.float64)
    C = scm_parent_covariances(B, parents, [(), (0,), (1,)], torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64), s=s)
    assert C[0][0].shape == (0, 0) and torch.allclose(C[0][1], torch.tensor([[1.0]], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(C[0][2], torch.tensor([[a * a + 0.25]], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(C[1][2], torch.tensor([[a * a * 2.25 + 0.25]], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(C[2][2], torch.tensor([[2.25]], dtype=torch.float64), atol=1e-14)

    gen, q, n_mc = torch.Generator().manual_seed(2650), 4, 200_000
    p_dag = torch.tensor([[False, False, False, False], [True, False, False, False],
                          [True, True, False, False], [False, True, True, False]])
    B_dag = torch.randn((q, q), generator=gen, dtype=torch.float64) * p_dag.to(torch.float64)
    sig_dag, t_list = 0.5 + torch.rand(q, generator=gen, dtype=torch.float64), [(), (0,), (1,), (2,)]
    C_dag = scm_parent_covariances(B_dag, p_dag, t_list, sig_dag, s=1.2)
    for t_idx, T in enumerate(t_list):
        X = torch.zeros((n_mc, q), dtype=torch.float64)
        for j in range(q):
            X[:, j] = (1.2 * torch.randn(n_mc, generator=gen, dtype=torch.float64) if j in T
                       else X @ B_dag[j] + sig_dag[j] * torch.randn(n_mc, generator=gen, dtype=torch.float64))
        for j in range(q):
            pa = torch.nonzero(p_dag[j], as_tuple=False).flatten()
            if pa.numel() > 0:
                cov_mc = (X[:, pa].T @ X[:, pa]) / n_mc
                assert float(torch.linalg.norm(C_dag[t_idx][j] - cov_mc).item()) <= 3e-2 * float(torch.linalg.norm(C_dag[t_idx][j]).item())


def test_allocation_vs_simplex_grid() -> None:
    gen, q, targets = torch.Generator().manual_seed(2651), 4, [(), (0,), (1,), (2,)]
    grid = torch.tensor(
        [[i, j, k, 60 - i - j - k] for i in range(61) for j in range(61 - i) for k in range(61 - i - j)],
        dtype=torch.float64,
    ) / 60.0
    p_dag = torch.tensor([[False, False, False, False], [True, False, False, False],
                          [True, True, False, False], [True, False, True, False]])
    for _ in range(3):
        sig = 0.5 + torch.rand(q, generator=gen, dtype=torch.float64)
        tau = float(0.6 + torch.rand((), generator=gen, dtype=torch.float64).item())
        acc = [[torch.zeros((int(p_dag[j].sum().item()), int(p_dag[j].sum().item())), dtype=torch.float64) for j in range(q)] for _ in targets]
        for _ in range(200):
            C_w = scm_parent_covariances(tau * torch.randn((q, q), generator=gen, dtype=torch.float64) * p_dag.to(torch.float64), p_dag, targets, sig)
            for t in range(len(targets)):
                for j in range(q):
                    acc[t][j] += C_w[t][j] / 200.0

        res = intervention_allocation(acc, targets, 25, sig, tau=tau, tol=1e-10)
        assert res["gap"] <= 1e-8 and res["converged"] is True
        blocks, _ = _build_node_blocks(acc, targets, 25, sig)
        inv_tau2 = 1.0 / (tau ** 2)
        grid_psi = sum(
            torch.linalg.slogdet(inv_tau2 * torch.eye(A_j.shape[-1], dtype=torch.float64) + torch.einsum("gk,kij->gij", grid, A_j)).logabsdet
            for A_j in blocks
        )
        grid_best = float(grid_psi.max().item())
        assert res["value"] >= grid_best - 1e-12
        for _ in range(20):
            u = -torch.rand(len(targets), generator=gen, dtype=torch.float64).clamp_min(1e-12).log()
            psi_r, _, gap_r = _eval_allocation(u / u.sum(), blocks, inv_tau2)
            assert gap_r >= grid_best - psi_r - 1e-12
