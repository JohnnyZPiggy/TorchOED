"""Tests for P16 gate §268: total_effect_gradient and certified effect_allocation."""

import pytest
import torch

from torchoed.causal import _build_node_blocks, _eval_effect, effect_allocation, scm_parent_covariances, total_effect_gradient


def test_oracle_268e_chain() -> None:
    B = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    parents = B != 0.0
    sigma = torch.ones(3, dtype=torch.float64)
    targets = [(), (0,), (1,), (2,)]
    moments = scm_parent_covariances(B, parents, targets, sigma)

    theta, c = total_effect_gradient(B, parents, source=0, target=2)
    assert abs(theta.item() - 1.0) < 1e-14
    assert c[0].numel() == 0
    assert torch.allclose(c[1], torch.tensor([1.0], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(c[2], torch.tensor([1.0], dtype=torch.float64), atol=1e-14)

    Q = [torch.outer(cj, cj) for cj in c]
    res = effect_allocation(moments, targets, 10, sigma, Q)
    assert res["converged"] and res["gap"] <= 1e-10
    assert abs(res["value"] - 32.0 / 231.0) < 1e-12
    assert float((res["weights"][2] + res["weights"][3]).item()) <= 1e-9

    blocks, _ = _build_node_blocks(moments, targets, 10, sigma)
    _, b_obs, _ = _eval_effect(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64), blocks, Q[1:], 1.0)
    b_exp = torch.tensor([6830.0 / 53361.0, 6830.0 / 53361.0, 10.0 / 441.0, 10.0 / 121.0], dtype=torch.float64)
    assert torch.allclose(b_obs, b_exp, atol=1e-14, rtol=0.0)

    Q_dir = [torch.zeros((0, 0), dtype=torch.float64), torch.zeros((1, 1), dtype=torch.float64), torch.ones((1, 1), dtype=torch.float64)]
    res_dir = effect_allocation(moments, targets, 10, sigma, Q_dir)
    assert abs(res_dir["value"] - 1.0 / 21.0) < 1e-12

    with pytest.raises(ValueError, match="degenerate linearization"):
        effect_allocation(moments, targets, 10, sigma, [torch.zeros_like(q) for q in Q])


def test_gradient_finite_differences_4node() -> None:
    g = torch.Generator().manual_seed(268)
    parents = torch.tril(torch.ones((4, 4), dtype=torch.bool), diagonal=-1)
    B = torch.zeros((4, 4), dtype=torch.float64)
    B[parents] = torch.randn(int(parents.sum().item()), generator=g, dtype=torch.float64) * 0.6
    _, c = total_effect_gradient(B, parents, source=0, target=3)
    eye = torch.eye(4, dtype=torch.float64)
    h = 1e-6
    for b in range(4):
        pa = torch.nonzero(parents[b], as_tuple=False).flatten()
        for k, a in enumerate(pa.tolist()):
            Bp, Bm = B.clone(), B.clone()
            Bp[b, a] += h
            Bm[b, a] -= h
            fd = (torch.linalg.solve(eye - Bp, eye)[3, 0] - torch.linalg.solve(eye - Bm, eye)[3, 0]).item() / (2.0 * h)
            assert abs(c[b][k].item() - fd) < 1e-8


def test_certificate_vs_simplex_grid() -> None:
    targets = [(), (0,), (1,), (2,)]
    parents = torch.tril(torch.ones((4, 4), dtype=torch.bool), diagonal=-1)
    grid = []
    for i in range(61):
        for j in range(61 - i):
            for k in range(61 - i - j):
                grid.append([i / 60.0, j / 60.0, k / 60.0, (60 - i - j - k) / 60.0])
    W_grid = torch.tensor(grid, dtype=torch.float64)

    for idx, seed in enumerate((2681, 2682, 2683)):
        g = torch.Generator().manual_seed(seed)
        B = torch.zeros((4, 4), dtype=torch.float64)
        B[parents] = torch.randn(6, generator=g, dtype=torch.float64) * 0.5
        sigma = 0.5 + torch.rand(4, generator=g, dtype=torch.float64)
        moments = scm_parent_covariances(B, parents, targets, sigma)
        if idx < 2:
            _, c = total_effect_gradient(B, parents, 0, 3)
            Q = [torch.outer(cj, cj) for cj in c]
        else:
            Q = [torch.zeros((int(parents[b].sum()), int(parents[b].sum())), dtype=torch.float64) for b in range(4)]
            for _ in range(50):
                Bd = torch.zeros((4, 4), dtype=torch.float64)
                Bd[parents] = B[parents] + 0.3 * torch.randn(6, generator=g, dtype=torch.float64)
                _, cd = total_effect_gradient(Bd, parents, 0, 3)
                for b in range(4):
                    Q[b] += torch.outer(cd[b], cd[b]) / 50.0
        res = effect_allocation(moments, targets, 10, sigma, Q)

        # Evaluate v on simplex grid and 20 random xi
        blocks = []
        active_Q = []
        for j in range(4):
            pj = int(parents[j].sum().item())
            if pj == 0:
                continue
            sc = 10.0 / float(sigma[j].item() ** 2)
            blocks.append(torch.stack([torch.zeros((pj, pj), dtype=torch.float64) if j in T else sc * moments[t][j] for t, T in enumerate(targets)]))
            active_Q.append(Q[j])

        def _v_batch(W: torch.Tensor) -> torch.Tensor:
            vals = torch.zeros(W.shape[0], dtype=torch.float64)
            for A_j, Q_j in zip(blocks, active_Q):
                H = torch.eye(A_j.shape[-1], dtype=torch.float64) + torch.einsum("nt,tab->nab", W, A_j)
                L = torch.linalg.cholesky(0.5 * (H + H.transpose(-1, -2)))
                vals += torch.cholesky_solve(Q_j.expand(W.shape[0], -1, -1), L).diagonal(dim1=-2, dim2=-1).sum(-1)
            return vals

        grid_best = float(_v_batch(W_grid).min().item())
        assert res["value"] <= grid_best + 1e-12

        rand_w = torch.rand((20, 4), generator=g, dtype=torch.float64)
        rand_w = rand_w / rand_w.sum(dim=1, keepdim=True)
        for w in rand_w:
            v_w, b_w = 0.0, torch.zeros(4, dtype=torch.float64)
            for A_j, Q_j in zip(blocks, active_Q):
                H = torch.eye(A_j.shape[-1], dtype=torch.float64) + torch.tensordot(w, A_j, dims=([0], [0]))
                L = torch.linalg.cholesky(0.5 * (H + H.T))
                W_j = torch.cholesky_solve(Q_j, L)
                v_w += float(W_j.diagonal().sum().item())
                b_w += torch.einsum("ab,tba->t", torch.cholesky_solve(W_j.T, L), A_j)
            gap_w = float(b_w.max().item()) - float((w * b_w).sum().item())
            assert gap_w + 1e-12 >= v_w - grid_best
