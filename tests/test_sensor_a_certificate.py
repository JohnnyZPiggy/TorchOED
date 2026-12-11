"""Tests for matrix-free A-optimal sensor-placement certificate (§209)."""

import pytest
import torch

from torchoed.certificates.sensor import sensor_a_certificate


def test_exact_oracle() -> None:
    u = torch.tensor(
        [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
        dtype=torch.float64,
    )
    w = torch.full((4,), 0.5, dtype=torch.float64)
    out = sensor_a_certificate(
        u, w, 2, gamma_half=lambda v: v, gamma_norm_bound=1.0,
        generator=torch.Generator().manual_seed(209),
    )
    third = torch.full((4,), 1.0 / 3.0, dtype=torch.float64)
    assert isinstance(out["c_lower"], torch.Tensor) and isinstance(out["c_upper"], torch.Tensor)
    torch.testing.assert_close(out["c_lower"], third, atol=1e-10, rtol=0.0)
    torch.testing.assert_close(out["c_upper"], third, atol=1e-10, rtol=0.0)
    assert float(out["gap_upper"]) <= 1e-9
    assert float(out["phi_lower"]) <= 5.0 / 3.0


def test_dense_oracle_inexact_and_exact() -> None:
    gen = torch.Generator().manual_seed(2090)
    for _ in range(10):
        n = int(torch.randint(8, 41, (), generator=gen))
        m = int(torch.randint(10, 31, (), generator=gen))
        k = int(torch.randint(2, min(9, m), (), generator=gen))
        raw = torch.randn((n, n), generator=gen, dtype=torch.float64)
        gamma = (raw @ raw.T) / n + 0.5 * torch.eye(n, dtype=torch.float64)
        evals, evecs = torch.linalg.eigh(gamma)
        l_mat = (evecs * evals.sqrt()) @ evecs.T
        b_bound = float(evals.max().sqrt().item()) * (1.0 + 1e-12)
        g_mat = torch.randn((m, n), generator=gen, dtype=torch.float64)
        u = l_mat @ g_mat.T
        sigma = float(0.5 + 1.5 * torch.rand((), generator=gen, dtype=torch.float64))
        w = torch.full((m,), k / m, dtype=torch.float64)
        w = (w + 0.2 * torch.randn(m, generator=gen, dtype=torch.float64)).clamp(0.05, 0.95)
        w = w * (k / w.sum())
        if float(w.max()) > 1.0:
            w = torch.full((m,), k / m, dtype=torch.float64)

        a_mat = torch.eye(n, dtype=torch.float64) + (1.0 / (sigma * sigma)) * (u * w) @ u.T
        c_exact = (l_mat @ torch.linalg.solve(a_mat, u)).square().sum(dim=0)
        g_exact = float((1.0 / (sigma * sigma)) * (torch.topk(c_exact, k).values.sum() - torch.dot(w, c_exact)))

        for cg_it in (3, 1000):
            out = sensor_a_certificate(
                u, w, k, gamma_half=lambda v, lm=l_mat: lm @ v, gamma_norm_bound=b_bound,
                sigma=sigma, probes=16, cg_max_iter=cg_it,
                generator=torch.Generator().manual_seed(17 + cg_it),
            )
            assert isinstance(out["c_lower"], torch.Tensor) and isinstance(out["c_upper"], torch.Tensor)
            assert bool(torch.all(out["c_lower"] - 1e-12 <= c_exact))
            assert bool(torch.all(c_exact <= out["c_upper"] + 1e-12))
            assert float(out["gap_upper"]) >= g_exact - 1e-12
            if cg_it == 1000 and g_exact > 1e-12:
                assert abs(float(out["gap_upper"]) - g_exact) / g_exact <= 1e-6


def test_hutchinson_coverage() -> None:
    gen = torch.Generator().manual_seed(2091)
    n, m, k = 20, 15, 5
    raw = torch.randn((n, n), generator=gen, dtype=torch.float64)
    evals, evecs = torch.linalg.eigh((raw @ raw.T) / n + 0.3 * torch.eye(n, dtype=torch.float64))
    l_mat = (evecs * evals.sqrt()) @ evecs.T
    b_bound = float(evals.max().sqrt().item()) * (1.0 + 1e-12)
    u = l_mat @ torch.randn((n, m), generator=gen, dtype=torch.float64)
    w = torch.full((m,), k / m, dtype=torch.float64)
    a_mat = torch.eye(n, dtype=torch.float64) + (u * w) @ u.T
    phi_exact = float(torch.trace(l_mat @ torch.linalg.solve(a_mat, l_mat)))

    failures = 0
    for seed in range(200):
        out = sensor_a_certificate(
            u, w, k, gamma_half=lambda v, lm=l_mat: lm @ v, gamma_norm_bound=b_bound,
            eps=0.1, delta=0.05, generator=torch.Generator().manual_seed(seed),
        )
        if float(out["phi_lower"]) > phi_exact:
            failures += 1
    assert failures <= 10


def test_validation_errors() -> None:
    u = torch.eye(4, dtype=torch.float64)
    with pytest.raises(ValueError):
        sensor_a_certificate(u, torch.ones(4, dtype=torch.float64), 2, gamma_half=lambda v: v, gamma_norm_bound=1.0)
    with pytest.raises(ValueError):
        sensor_a_certificate(u, torch.full((4,), 0.5, dtype=torch.float64), 2, gamma_half=lambda v: v, gamma_norm_bound=0.0)
    with pytest.raises(ValueError):
        sensor_a_certificate(u, torch.full((4,), 0.5, dtype=torch.float64), 2, gamma_half=lambda v: v, gamma_norm_bound=1.0, probe_batch=0)


def test_probe_batch_bit_identical_and_chunked() -> None:
    u = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=torch.float64)
    w = torch.full((4,), 0.5, dtype=torch.float64)
    out = sensor_a_certificate(u, w, 2, gamma_half=lambda v: v, gamma_norm_bound=1.0, probes=8, generator=torch.Generator().manual_seed(77))
    v = (torch.randint(0, 2, (3, 8), generator=torch.Generator().manual_seed(77)) * 2 - 1).to(dtype=torch.float64)
    apply_a = lambda x: x + u @ (w[:, None] * (u.T @ x))  # noqa: E731
    from torchoed.certificates.sensor import _batched_cg
    z_p, it_c = _batched_cg(apply_a, v, 1e-8, 1000)
    phi_ref = float((2.0 * (v * z_p).sum(dim=0) - (z_p * apply_a(z_p)).sum(dim=0)).clamp_min(0.0).mean().item() / 1.1)
    assert out["phi_lower"] == phi_ref and out["efficiency_lower"] == max(0.0, 1.0 - float(out["gap_upper"]) / phi_ref)
    assert out["probes"] == 8 and out["cg_iterations"] >= it_c

    out_c = sensor_a_certificate(u, w, 2, gamma_half=lambda v: v, gamma_norm_bound=1.0, probes=40, probe_batch=7, generator=torch.Generator().manual_seed(88))
    g_ref, tot = torch.Generator().manual_seed(88), 0.0
    for done in range(0, 40, 7):
        vc = (torch.randint(0, 2, (3, min(7, 40 - done)), generator=g_ref) * 2 - 1).to(dtype=torch.float64)
        zc, _ = _batched_cg(apply_a, vc, 1e-8, 1000)
        tot += float((2.0 * (vc * zc).sum(dim=0) - (zc * apply_a(zc)).sum(dim=0)).clamp_min(0.0).sum().item())
    assert abs(float(out_c["phi_lower"]) - tot / 40.0 / 1.1) <= 1e-12
