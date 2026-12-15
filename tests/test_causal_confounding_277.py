"""Tests for hidden confounding with known error covariance (P16 gate §277)."""
import pytest
import torch
from torchoed.causal import scm_parent_covariances, total_effect_gradient
from torchoed.causal_budget import budgeted_allocation, effect_objective
from torchoed.causal_confounding import confounded_effect_objective, confounded_information

DT = torch.float64


def _random_dag(q: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    parents, B = torch.zeros((q, q), dtype=torch.bool), torch.zeros((q, q), dtype=DT)
    for j in range(1, q):
        for i in range(j):
            if float(torch.rand((), generator=g, dtype=DT).item()) < 0.65:
                parents[j, i], B[j, i] = True, float(torch.randn((), generator=g, dtype=DT).item()) * 0.7
    if not bool(parents.any()):
        parents[1, 0], B[1, 0] = True, 0.8
    return B, parents


def _sigma_t(B: torch.Tensor, omega: torch.Tensor, T: tuple[int, ...], s: float) -> torch.Tensor:
    q, B_t, Dm = B.shape[0], B.clone(), torch.zeros_like(omega)
    u = [k for k in range(q) if k not in T]
    if T:
        B_t[list(T)], Dm[list(T), list(T)] = 0.0, s * s
    if u:
        idx = torch.tensor(u, dtype=torch.int64)
        Dm[idx[:, None], idx] = omega[idx[:, None], idx]
    inv = torch.linalg.inv(torch.eye(q, dtype=DT) - B_t)
    return inv @ Dm @ inv.T


def test_oracle_277e_two_node():
    B = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=DT)
    omega = torch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=DT)
    targets = [(), (0,), (1,)]
    info = confounded_information(B, B != 0.0, targets, omega, s=1.0).squeeze(-1).squeeze(-1)
    assert torch.allclose(info, torch.tensor([4.0 / 3.0, 1.0, 0.0], dtype=DT), atol=1e-15, rtol=0.0)
    F = confounded_effect_objective(B, B != 0.0, targets, omega, 0, 1, tau=1.0, s=1.0)
    res = budgeted_allocation(F, torch.ones(3, dtype=DT), 50.0)
    assert res["counts"].tolist() == [50, 0, 0]
    assert abs(float(res["value"]) - (-3.0 / 203.0)) <= 1e-14
    assert abs(F(torch.tensor([0.0, 50.0, 0.0], dtype=DT))[0] - (-1.0 / 51.0)) <= 1e-14


def test_oracle_three_nodes_costs():
    B = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=DT)
    omega = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.6], [0.0, 0.6, 1.0]], dtype=DT)
    costs = torch.tensor([1.0, 2.0, 2.0, 2.0], dtype=DT)
    F = confounded_effect_objective(B, B != 0.0, [(), (0,), (1,), (2,)], omega, 0, 2, tau=1.0, s=2.0)
    for bud, cnts, val in [(20.0, [0, 10, 0, 0], -0.03338170009155137), (60.0, [0, 30, 0, 0], -0.011347264732720918)]:
        r = budgeted_allocation(F, costs, bud)
        assert r["counts"].tolist() == cnts and abs(float(r["value"]) - val) <= 1e-12 and float(r["loss"]) <= 1e-12


def test_reduction_diagonal_omega():
    g, targets = torch.Generator().manual_seed(2770), [(), (0,), (1,), (2,), (3,)]
    for _ in range(10):
        B, parents = _random_dag(4, g)
        parents[1, 0] = parents[2, 1] = parents[3, 2] = True
        B[1, 0], B[2, 1], B[3, 2] = 0.7, -0.6, 0.8
        sigma = 0.5 + torch.rand(4, generator=g, dtype=DT)
        moments = scm_parent_covariances(B, parents, targets, sigma, s=1.0)
        Q = [torch.outer(c, c) for c in total_effect_gradient(B, parents, 0, 3)[1]]
        F_ref = effect_objective(moments, targets, sigma, Q, tau=1.0)
        F_new = confounded_effect_objective(B, parents, targets, torch.diag(sigma.square()), 0, 3, tau=1.0, s=1.0)
        n = 1.0 + 5.0 * torch.rand(len(targets), generator=g, dtype=DT)
        v0, g0 = F_ref(n)
        v1, g1 = F_new(n)
        assert abs(v1 - v0) <= 1e-12 and torch.allclose(g1, g0, atol=1e-12, rtol=1e-12)


def test_independent_oracle_central_differences():
    g, h = torch.Generator().manual_seed(2771), 1e-6
    for idx in range(20):
        q = 2 + (idx % 3)
        B, parents = _random_dag(q, g)
        A = torch.randn((q, q), generator=g, dtype=DT)
        omega = A @ A.T + 0.5 * torch.eye(q, dtype=DT)
        s = 0.7 + float(torch.rand((), generator=g, dtype=DT).item())
        targets = [(), (0,), (q - 1,)] + ([(0, q - 1)] if q >= 3 else [])
        info, edges = confounded_information(B, parents, targets, omega, s=s), torch.nonzero(parents)
        E = edges.shape[0]
        for t_idx, T in enumerate(targets):
            S_inv, dS = torch.linalg.inv(_sigma_t(B, omega, T, s)), []
            for e in range(E):
                j, i = int(edges[e, 0].item()), int(edges[e, 1].item())
                Bp, Bm = B.clone(), B.clone()
                Bp[j, i] += h
                Bm[j, i] -= h
                dS.append((_sigma_t(Bp, omega, T, s) - _sigma_t(Bm, omega, T, s)) / (2.0 * h))
            ref = torch.tensor([[0.5 * float(((S_inv @ dS[a]) * (S_inv @ dS[b]).T).sum().item()) for b in range(E)] for a in range(E)], dtype=DT)
            assert float((info[t_idx] - ref).abs().max().item()) <= 1e-7 * max(float(ref.abs().max().item()), 1.0)


def test_value_errors():
    B = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=DT)
    with pytest.raises(ValueError):
        confounded_information(B, B != 0.0, [()], torch.tensor([[1.0, 0.2], [0.0, 1.0]], dtype=DT))
    with pytest.raises(ValueError):
        confounded_information(B, B != 0.0, [()], torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=DT))
    with pytest.raises(ValueError):
        confounded_effect_objective(B, B != 0.0, [()], torch.eye(2, dtype=DT), 1, 0)
