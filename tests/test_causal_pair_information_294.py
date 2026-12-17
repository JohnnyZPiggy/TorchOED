"""Tests for exact K=2 Gaussian graph information and allocation (P16 gate §294, #2058)."""
import math
import pytest
import torch

from torchoed.causal import graph_pair_allocation, graph_pair_information

DT = torch.float64


def _family_290a() -> list[list[torch.Tensor]]:
    sig_a = torch.diag(torch.tensor([100.0, 1.0], dtype=DT))
    sig_b_obs = torch.tensor([[0.01, 0.01], [0.01, 1.01]], dtype=DT)
    sig_b_do = torch.tensor([[100.0, 100.0], [100.0, 101.0]], dtype=DT)
    return [[sig_a, sig_a], [sig_b_obs, sig_b_do]]


def _gen_eigvals(sig_a: torch.Tensor, sig_b: torch.Tensor) -> torch.Tensor:
    L = torch.linalg.cholesky(sig_a)
    M = torch.linalg.solve_triangular(L, sig_b, upper=False)
    M = torch.linalg.solve_triangular(L, M.T, upper=False).T
    return torch.linalg.eigvalsh(0.5 * (M + M.T))


def _quad_roots(b: float, c: float) -> torch.Tensor:
    disc = math.sqrt(b * b - 4.0 * c)
    return torch.tensor([(b - disc) / 2.0, (b + disc) / 2.0], dtype=DT)


def test_closed_values_and_allocation_294d() -> None:
    covs = _family_290a()
    assert torch.allclose(_gen_eigvals(covs[0][0], covs[1][0]), _quad_roots(1.0101, 1e-4), rtol=1e-12, atol=1e-12)
    assert torch.allclose(_gen_eigvals(covs[0][1], covs[1][1]), _quad_roots(102.0, 1.0), rtol=1e-12, atol=1e-12)

    p_small = torch.tensor([1.0 - 1e-5, 1e-5], dtype=DT)
    assert math.isclose(graph_pair_information(covs, p_small, torch.tensor([1.0, 0.0], dtype=DT)), 4.10987e-5, rel_tol=1e-5)
    assert math.isclose(graph_pair_information(covs, p_small, torch.tensor([0.0, 1.0], dtype=DT)), 9.05641e-5, rel_tol=1e-5)

    alloc_small = graph_pair_allocation(covs, p_small, n=2)
    assert alloc_small["counts"].tolist() == [0, 2]
    for got, ref in zip(alloc_small["values"].tolist(), [8.19574e-5, 1.05149e-4, 1.16263e-4]):
        assert math.isclose(got, ref, rel_tol=1e-5)

    p_med = torch.tensor([0.99, 0.01], dtype=DT)
    alloc_med = graph_pair_allocation(covs, p_med, n=2)
    assert alloc_med["counts"].tolist() == [2, 0]
    for got, ref in zip(alloc_med["values"].tolist(), [0.0542412, 0.0528710, 0.0536567]):
        assert math.isclose(got, ref, rel_tol=1e-5)


@pytest.mark.parametrize("lam,p", [(0.05, 0.3), (3.0, 0.5), (40.0, 0.01)])
def test_independent_quadrature_oracle(lam: float, p: float) -> None:
    s = max(1.0, math.sqrt(lam))
    y = torch.linspace(-40.0 * s, 40.0 * s, 400_001, dtype=DT)
    log_p0 = -0.5 * (math.log(2.0 * math.pi) + y * y)
    log_p1 = -0.5 * (math.log(2.0 * math.pi * lam) + (y * y) / lam)
    log_a = math.log1p(-p) + log_p0
    log_b = math.log(p) + log_p1
    log_mix = torch.logaddexp(log_a, log_b)
    q0 = torch.exp(log_a - log_mix)
    q1 = torch.exp(log_b - log_mix)
    ent = -(torch.where(q0 > 0, q0 * (log_a - log_mix), 0.0) + torch.where(q1 > 0, q1 * (log_b - log_mix), 0.0))
    exp_ent = float(torch.trapezoid(torch.exp(log_mix) * ent, y).item())
    h_p = -p * math.log(p) - (1.0 - p) * math.log1p(-p)
    oracle = h_p - exp_ent

    covs = [[torch.tensor([[1.0]], dtype=DT)], [torch.tensor([[lam]], dtype=DT)]]
    got = graph_pair_information(covs, torch.tensor([1.0 - p, p], dtype=DT), torch.tensor([1.0], dtype=DT))
    assert math.isclose(got, oracle, rel_tol=1e-7)


def test_high_precision_reference_value() -> None:
    lam, p = 3.86, 1.78e-6
    covs = [[torch.tensor([[1.0]], dtype=DT)], [torch.tensor([[lam]], dtype=DT)]]
    got = graph_pair_information(covs, torch.tensor([1.0 - p, p], dtype=DT), torch.tensor([1.0], dtype=DT))
    assert math.isclose(got, 1.33531249794755e-6, rel_tol=1e-7)


def test_boundary_three_candidates_raises() -> None:
    eye = torch.eye(2, dtype=DT)
    with pytest.raises(ValueError):
        graph_pair_information([[eye], [eye], [eye]], torch.tensor([0.5, 0.5], dtype=DT), torch.tensor([1.0], dtype=DT))
    with pytest.raises(ValueError):
        graph_pair_allocation([[eye], [eye], [eye]], torch.tensor([0.5, 0.5], dtype=DT), n=1)


def test_real_count_gradient_295b() -> None:
    from torchoed.causal import _pair_g_terms, _pair_psi_and_grad

    covs = [
        [torch.eye(2, dtype=DT), torch.eye(1, dtype=DT)],
        [torch.diag(torch.tensor([0.2, 3.0], dtype=DT)), torch.tensor([[5.0]], dtype=DT)],
    ]
    prior = torch.tensor([0.7, 0.3], dtype=DT)
    counts = torch.tensor([1.7, 2.4], dtype=DT)
    _, grad = _pair_psi_and_grad(_pair_g_terms(covs), prior, counts, need_grad=True)
    assert grad is not None and bool((grad > 0.0).all())
    h = 1e-4
    for i in range(2):
        e = torch.zeros(2, dtype=DT)
        e[i] = h
        fd = (graph_pair_information(covs, prior, counts + e) - graph_pair_information(covs, prior, counts - e)) / (2.0 * h)
        assert math.isclose(float(grad[i].item()), fd, rel_tol=1e-6)


def test_mirror_rounding_certificate_vs_enumeration_295d() -> None:
    covs_290 = _family_290a()
    for p in (1e-4, 1e-2):
        prior = torch.tensor([1.0 - p, p], dtype=DT)
        for n in (4, 8):
            m_res = graph_pair_allocation(covs_290, prior, n, method="mirror")
            e_res = graph_pair_allocation(covs_290, prior, n, method="enumerate")
            assert m_res["information"] >= m_res["continuous_information"] - m_res["rounding_gap_bound"] - 1e-12
            assert m_res["information"] <= e_res["information"] + 1e-12
    g = torch.Generator().manual_seed(295)
    for idx in range(6):
        T = int(torch.randint(2, 5, (1,), generator=g).item())
        cov_a, cov_b = [], []
        for _ in range(T):
            d = int(torch.randint(1, 4, (1,), generator=g).item())
            lam = torch.exp(torch.empty(d, dtype=DT).uniform_(-4.0, 4.0, generator=g))
            cov_a.append(torch.eye(d, dtype=DT))
            cov_b.append(torch.diag(lam))
        p = 0.5 if idx % 2 == 0 else 0.05
        prior = torch.tensor([1.0 - p, p], dtype=DT)
        m_res = graph_pair_allocation([cov_a, cov_b], prior, 6, method="mirror")
        e_res = graph_pair_allocation([cov_a, cov_b], prior, 6, method="enumerate")
        assert m_res["information"] >= m_res["continuous_information"] - m_res["rounding_gap_bound"] - 1e-12
        assert m_res["information"] <= e_res["information"] + 1e-12


def test_mirror_scale_t4_n100_295() -> None:
    import time

    covs = _family_290a()
    g = torch.Generator().manual_seed(2950)
    for _ in range(2):
        lam = torch.exp(torch.empty(2, dtype=DT).uniform_(-4.0, 4.0, generator=g))
        covs[0].append(torch.eye(2, dtype=DT))
        covs[1].append(torch.diag(lam))
    prior = torch.tensor([1.0 - 1e-3, 1e-3], dtype=DT)
    t0 = time.perf_counter()
    res = graph_pair_allocation(covs, prior, 100, method="mirror")
    dt = time.perf_counter() - t0
    assert dt < 10.0
    assert int(res["counts"].sum().item()) == 100
    assert res["information"] >= res["continuous_information"] - res["rounding_gap_bound"] - 1e-12


def test_mirror_invalid_method_raises() -> None:
    with pytest.raises(ValueError):
        graph_pair_allocation(_family_290a(), torch.tensor([0.5, 0.5], dtype=DT), 4, method="newton")
