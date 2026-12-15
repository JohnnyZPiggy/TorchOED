"""Tests for §270 noisy measurement Fisher information and robust allocation."""

from __future__ import annotations

import math

import pytest
import torch

from torchoed.quantum import apply_channel, pauli_settings, pauli_state, povm_fisher, robust_measurement_allocation


def test_oracle_270e_robust_and_noise() -> None:
    effects = pauli_settings(1)
    f1 = povm_fisher(*pauli_state(torch.tensor([0.0, 0.0, 0.9], dtype=torch.float64), 1), effects)[1]
    f2 = povm_fisher(*pauli_state(torch.tensor([0.9, 0.0, 0.0], dtype=torch.float64), 1), effects)[1]
    stack = torch.stack([f1, f2], dim=0)
    beta = math.sqrt(119.0 / 200.0)
    xi_star = torch.tensor([beta, 1.0, beta], dtype=torch.float64) / (1.0 + 2.0 * beta)
    val_star = 6.46544972410830249781575610742
    for mode in ("average", "worst"):
        res = robust_measurement_allocation(stack, "A", mode=mode, tol=1e-10)
        assert res["converged"] and torch.allclose(res["weights"], xi_star, atol=1e-6, rtol=0.0)
        assert abs(res["value"] - val_star) < 1e-9 and res["gap"] <= 1e-9 * res["value"]
        if mode == "worst":
            assert torch.allclose(res["multipliers"], torch.tensor([0.5, 0.5], dtype=torch.float64), atol=1e-6)

    eta = 0.1
    p = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=torch.complex128)
    kraus = torch.stack([math.sqrt(1.0 - 0.75 * eta) * p[0], *(math.sqrt(0.25 * eta) * p[i] for i in (1, 2, 3))])
    conf = torch.tensor([[0.98, 0.02], [0.02, 0.98]], dtype=torch.float64)
    _, fishers = povm_fisher(*apply_channel(*pauli_state(torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64), 1), kraus), effects, confusion=conf)
    exp = torch.zeros((3, 3, 3), dtype=torch.float64)
    exp[0, 0, 0], exp[1, 1, 1], exp[2, 2, 2] = 291600.0 / 364381.0, 291600.0 / 378961.0, 11664.0 / 12709.0
    assert torch.allclose(fishers, exp, atol=1e-14, rtol=0.0)


def test_noise_affine_and_tilted_dephasing() -> None:
    effects = pauli_settings(1)
    gamma, eps = 0.3, 0.02
    kraus = torch.tensor([[[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], [[0.0, math.sqrt(gamma)], [0.0, 0.0]]], dtype=torch.complex128)
    conf = torch.tensor([[1.0 - eps, eps], [eps, 1.0 - eps]], dtype=torch.float64)
    r = torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64)
    _, fishers = povm_fisher(*apply_channel(*pauli_state(r, 1), kraus), effects, confusion=conf)
    a_mat = torch.diag(torch.tensor([math.sqrt(1.0 - gamma), math.sqrt(1.0 - gamma), 1.0 - gamma], dtype=torch.float64))
    b_vec = torch.tensor([0.0, 0.0, gamma], dtype=torch.float64)
    c = 1.0 - 2.0 * eps
    for i in range(3):
        ai = a_mat[i]
        assert torch.allclose(fishers[i], (c * c) * torch.outer(ai, ai) / (1.0 - (c * (ai @ r + b_vec[i])) ** 2), atol=1e-13, rtol=0.0)

    t = 0.6
    rho_t, drho_t = pauli_state(torch.tensor([0.0, 0.0, t], dtype=torch.float64), 1)
    x_set = effects[0:1]
    assert abs(povm_fisher(rho_t, drho_t, x_set)[1][0, 2, 2].item()) < 1e-15
    s2 = 1.0 / math.sqrt(2.0)
    n_op = torch.tensor([[s2, s2], [s2, -s2]], dtype=torch.complex128)
    eye = torch.eye(2, dtype=torch.complex128)
    deph = torch.stack([0.5 * (eye + n_op), 0.5 * (eye - n_op)])
    assert abs(povm_fisher(*apply_channel(rho_t, drho_t, deph), x_set)[1][0, 2, 2].item() - 1.0 / (4.0 - t * t)) < 1e-14


def test_readout_monotonicity() -> None:
    gen = torch.Generator().manual_seed(270)
    effects = pauli_settings(1)
    for _ in range(10):
        vec = torch.randn(3, generator=gen, dtype=torch.float64)
        r = vec / vec.norm() * (0.1 + 0.8 * torch.rand(1, generator=gen, dtype=torch.float64).item())
        rho, drho = pauli_state(r, 1)
        c_raw = torch.rand((2, 2), generator=gen, dtype=torch.float64) + 0.05
        conf = c_raw / c_raw.sum(dim=0, keepdim=True)
        assert torch.linalg.eigvalsh(povm_fisher(rho, drho, effects)[1] - povm_fisher(rho, drho, effects, confusion=conf)[1]).min().item() >= -1e-12


def test_certificate_vs_scipy_oracle() -> None:
    scipy_opt = pytest.importorskip("scipy.optimize")
    import numpy as np

    gen = torch.Generator().manual_seed(2701)
    for _ in range(6):
        a = torch.randn((3, 5, 3, 3), generator=gen, dtype=torch.float64)
        stack = torch.einsum("lsik,lsjk->lsij", a, a) + 0.05 * torch.eye(3, dtype=torch.float64)
        f_np = stack.numpy()
        for crit in ("A", "D"):
            for mode in ("average", "worst"):
                res = robust_measurement_allocation(stack, crit, mode=mode, tol=1e-5, max_iter=150)

                def obj(w_np: np.ndarray) -> float:
                    ms = np.einsum("s,lsab->lab", w_np, f_np)
                    vals = [float(np.trace(np.linalg.inv(m))) if crit == "A" else float(-np.linalg.slogdet(m)[1]) for m in ms]
                    return float(np.mean(vals) if mode == "average" else np.max(vals))

                ref_vals = []
                for s in range(3):
                    opt = scipy_opt.minimize(
                        obj, np.full(5, 0.2) if s == 0 else np.random.default_rng(s).dirichlet(np.ones(5)),
                        method="SLSQP", bounds=[(0.0, 1.0)] * 5,
                        constraints={"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
                        options={"ftol": 1e-12, "maxiter": 200},
                    )
                    if np.isfinite(opt.x).all() and np.clip(opt.x, 0.0, None).sum() > 0.0:
                        xw = np.clip(opt.x, 0.0, None)
                        ref_vals.append(obj(xw / xw.sum()))
                ref = min(ref_vals)
                sigma = res["value"] if crit == "A" else 3.0
                assert res["value"] - ref <= res["gap"] + 1e-8 * sigma
                for _ in range(10):
                    w_r = torch.rand(5, generator=gen, dtype=torch.float64) + 0.1
                    w_r = w_r / w_r.sum()
                    m_r = torch.einsum("s,lsab->lab", w_r, stack)
                    inv_r = torch.linalg.inv(m_r)
                    phi_r = torch.diagonal(inv_r, dim1=-2, dim2=-1).sum(-1) if crit == "A" else -torch.linalg.slogdet(m_r).logabsdet
                    g_r = -torch.einsum("lab,lsba->ls", inv_r @ inv_r if crit == "A" else inv_r, stack)
                    val_r = phi_r.mean().item() if mode == "average" else phi_r.max().item()
                    sig_r = val_r if crit == "A" else 3.0
                    lam_r = torch.full((3,), 1.0 / 3.0, dtype=torch.float64) if mode == "average" else torch.softmax((phi_r - phi_r.max()) / (0.1 * sig_r), dim=0)
                    g_b = lam_r @ g_r
                    gap_r = (0.0 if mode == "average" else val_r - (lam_r @ phi_r).item()) + ((w_r @ g_b).item() - g_b.min().item())
                    assert gap_r >= val_r - ref - 1e-8 * sig_r


def test_worst_case_interior_point_and_hessians() -> None:
    scipy_opt = pytest.importorskip("scipy.optimize")
    import numpy as np

    gen0 = torch.Generator().manual_seed(1879)
    a0 = torch.randn((3, 5, 3, 3), generator=gen0, dtype=torch.float64)
    f0 = torch.einsum("lsik,lsjk->lsij", a0, a0) + 0.1 * torch.eye(3, dtype=torch.float64)
    w0 = torch.tensor([0.15, 0.25, 0.2, 0.1, 0.3], dtype=torch.float64)
    lam0 = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64)
    eps = 1e-6
    for crit in ("A", "D"):
        m0 = torch.einsum("s,lsab->lab", w0, f0)
        inv0 = torch.linalg.inv(m0)
        u0 = torch.einsum("lab,lsbc->lsac", inv0, f0)
        h_ana = (2.0 * torch.einsum("l,lsab,ltba->st", lam0, torch.einsum("lsab,lbc->lsac", u0, inv0), u0)
                 if crit == "A" else torch.einsum("l,lsab,ltba->st", lam0, u0, u0))
        h_fd = torch.zeros((5, 5), dtype=torch.float64)
        for t in range(5):
            e_t = torch.zeros(5, dtype=torch.float64); e_t[t] = eps
            g_p = torch.einsum("l,lab,lsba->s", lam0, torch.linalg.inv(torch.einsum("s,lsab->lab", w0 + e_t, f0)) @ (torch.linalg.inv(torch.einsum("s,lsab->lab", w0 + e_t, f0)) if crit == "A" else torch.eye(3, dtype=torch.float64)), f0)
            g_m = torch.einsum("l,lab,lsba->s", lam0, torch.linalg.inv(torch.einsum("s,lsab->lab", w0 - e_t, f0)) @ (torch.linalg.inv(torch.einsum("s,lsab->lab", w0 - e_t, f0)) if crit == "A" else torch.eye(3, dtype=torch.float64)), f0)
            h_fd[:, t] = -(g_p - g_m) / (2.0 * eps)
        assert torch.allclose(h_ana, h_fd, atol=1e-7, rtol=1e-7)

    conv_count = 0
    for seed in range(10):
        gen = torch.Generator().manual_seed(18790 + seed)
        l_n = int(torch.randint(2, 5, (1,), generator=gen).item())
        s_n = int(torch.randint(4, 8, (1,), generator=gen).item())
        while True:
            mats = torch.zeros((l_n, s_n, 3, 3), dtype=torch.float64)
            for li in range(l_n):
                for si in range(s_n):
                    rk = int(torch.randint(1, 4, (1,), generator=gen).item())
                    aa = torch.randn((3, rk), generator=gen, dtype=torch.float64)
                    mats[li, si] = aa @ aa.T
            if float(torch.linalg.eigvalsh(mats.mean(dim=1)).min().item()) > 1e-3:
                break
        f_np = mats.numpy()
        for crit in ("A", "D"):
            res = robust_measurement_allocation(mats, crit, mode="worst", tol=1e-6)
            conv_count += int(res["converged"])

            def obj(w_np: np.ndarray) -> float:
                ms = np.einsum("s,lsab->lab", w_np, f_np)
                vals = []
                for m in ms:
                    ev = np.linalg.eigvalsh(0.5 * (m + m.T))
                    if ev[0] <= 1e-12:
                        return 1e12
                    vals.append(float((1.0 / ev).sum()) if crit == "A" else float(-np.log(ev).sum()))
                return float(np.max(vals))

            refs = []
            for st in range(3):
                opt = scipy_opt.minimize(
                    obj, np.full(s_n, 1.0 / s_n) if st == 0 else np.random.default_rng(1879 + seed * 10 + st).dirichlet(np.ones(s_n)),
                    method="SLSQP", bounds=[(0.0, 1.0)] * s_n,
                    constraints={"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
                    options={"ftol": 1e-12, "maxiter": 200},
                )
                if np.isfinite(opt.x).all() and np.clip(opt.x, 0.0, None).sum() > 0.0:
                    xw = np.clip(opt.x, 0.0, None)
                    refs.append(obj(xw / xw.sum()))
            sigma = res["value"] if crit == "A" else 3.0
            assert res["value"] - min(refs) <= res["gap"] + 1e-8 * sigma
    assert conv_count >= 18, f"only {conv_count}/20 converged at tol=1e-6"
