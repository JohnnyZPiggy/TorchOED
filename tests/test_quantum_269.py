"""Tests for torchoed.quantum against §269 oracles and independent autograd/Lyapunov checks."""

from __future__ import annotations

import math

import pytest
import torch

from torchoed.quantum import (
    measurement_allocation,
    pauli_settings,
    pauli_state,
    povm_fisher,
    sld_fisher,
)


def test_oracle_1_qubit_269e() -> None:
    r = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)
    rho, drho = pauli_state(r, n_qubits=1)
    effects = pauli_settings(1)
    probs, fishers = povm_fisher(rho, drho, effects)
    expected_probs = torch.tensor([[0.65, 0.35], [0.40, 0.60], [0.75, 0.25]], dtype=torch.float64)
    assert torch.allclose(probs, expected_probs, atol=1e-14, rtol=0.0)

    expected_f = torch.zeros((3, 3, 3), dtype=torch.float64)
    expected_f[0, 0, 0] = 100.0 / 91.0
    expected_f[1, 1, 1] = 25.0 / 24.0
    expected_f[2, 2, 2] = 4.0 / 3.0
    assert torch.allclose(fishers, expected_f, atol=1e-14, rtol=0.0)

    j_mat = sld_fisher(rho, drho)
    expected_j = torch.tensor(
        [[71.0, -6.0, 15.0], [-6.0, 66.0, -10.0], [15.0, -10.0, 87.0]], dtype=torch.float64
    ) / 62.0
    assert torch.allclose(j_mat, expected_j, atol=1e-14, rtol=0.0)

    d_res = measurement_allocation(fishers, criterion="D")
    assert d_res["converged"]
    assert d_res["efficiency_bound"] >= 1.0 - 1e-8
    assert torch.allclose(d_res["weights"], torch.full((3,), 1.0 / 3.0, dtype=torch.float64), atol=1e-6)
    assert abs(d_res["value"] - (-2.87302211956105169)) < 1e-9

    a_res = measurement_allocation(fishers, criterion="A")
    assert a_res["converged"]
    assert a_res["efficiency_bound"] >= 1.0 - 1e-8
    w_a = torch.tensor([math.sqrt(91.0), math.sqrt(96.0), math.sqrt(75.0)], dtype=torch.float64)
    w_a = w_a / w_a.sum()
    assert torch.allclose(a_res["weights"], w_a, atol=1e-6)
    a_val_exact = (math.sqrt(91.0) + math.sqrt(96.0) + math.sqrt(75.0)) ** 2 / 100.0
    assert abs(a_res["value"] - a_val_exact) < 1e-9
    assert a_res["value"] > 131.0 / 50.0


def test_oracle_2_two_qubits_269f() -> None:
    theta = torch.zeros(15, dtype=torch.float64)
    rho, drho = pauli_state(theta, n_qubits=2)
    effects = pauli_settings(2)
    _, fishers = povm_fisher(rho, drho, effects)
    for idx in range(9):
        a, b = divmod(idx, 3)
        a1, b1 = a + 1, b + 1
        diag = torch.zeros(15, dtype=torch.float64)
        for p in (a1 * 4, b1, a1 * 4 + b1):
            diag[p - 1] = 1.0
        assert torch.allclose(fishers[idx], torch.diag(diag), atol=1e-14, rtol=0.0)

    unif = torch.full((9,), 1.0 / 9.0, dtype=torch.float64)
    d_res = measurement_allocation(fishers, criterion="D")
    a_res = measurement_allocation(fishers, criterion="A")
    assert d_res["efficiency_bound"] >= 1.0 - 1e-12
    assert a_res["efficiency_bound"] >= 1.0 - 1e-12
    assert torch.allclose(d_res["weights"], unif, atol=1e-12)
    assert torch.allclose(a_res["weights"], unif, atol=1e-12)
    assert abs(d_res["value"] - (-24.0 * math.log(3.0))) < 1e-10
    assert abs(a_res["value"] - 99.0) < 1e-10


def _random_rank1_povm_4(gen: torch.Generator) -> torch.Tensor:
    # Pair two antipodal axes with random positive weights summing to 2.
    u = torch.randn((2, 3), generator=gen, dtype=torch.float64)
    u = u / u.norm(dim=1, keepdim=True)
    n = torch.cat([u, -u], dim=0)
    p = 0.2 + 0.6 * torch.rand(1, generator=gen, dtype=torch.float64).item()
    w = torch.tensor([p, 1.0 - p, p, 1.0 - p], dtype=torch.float64)
    eye = torch.eye(2, dtype=torch.complex128)
    pauli = torch.tensor(
        [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=torch.complex128
    )
    bloch = torch.einsum("oi,ijk->ojk", n.to(torch.complex128), pauli)
    eff = 0.5 * w[:, None, None].to(torch.complex128) * (eye[None] + bloch)
    return eff.unsqueeze(0)


def test_independent_oracles_autograd_and_lyapunov() -> None:
    gen = torch.Generator().manual_seed(269)
    eye2 = torch.eye(2, dtype=torch.complex128)
    for _ in range(10):
        vec = torch.randn(3, generator=gen, dtype=torch.float64)
        rad = 0.1 + 0.8 * torch.rand(1, generator=gen, dtype=torch.float64).item()
        r = vec / vec.norm() * rad
        rho, drho = pauli_state(r, n_qubits=1)
        effects = _random_rank1_povm_4(gen)
        probs, fishers = povm_fisher(rho, drho, effects)
        p_det = probs[0].detach()

        def expected_nll(th: torch.Tensor) -> torch.Tensor:
            rho_t, _ = pauli_state(th, n_qubits=1)
            p_t = torch.einsum("ij,oji->o", rho_t, effects[0]).real
            return -(p_det * torch.log(p_t)).sum()

        f_auto = torch.autograd.functional.hessian(expected_nll, r)
        assert torch.norm(fishers[0] - f_auto) / torch.norm(f_auto) < 1e-10

        j_mat = sld_fisher(rho, drho)
        assert torch.linalg.eigvalsh(j_mat - fishers[0]).min().item() >= -1e-12

        # Vectorised Lyapunov: 0.5 * (I kron rho + rho^T kron I) vec(L_a) = vec(drho_a)
        lyap = 0.5 * (torch.kron(eye2, rho) + torch.kron(rho.T.contiguous(), eye2))
        ls = [torch.linalg.solve(lyap, drho[a].T.reshape(-1)).reshape(2, 2).T for a in range(3)]
        j_lyap = torch.empty((3, 3), dtype=torch.float64)
        for a in range(3):
            for b in range(3):
                j_lyap[a, b] = 0.5 * torch.trace(rho @ (ls[a] @ ls[b] + ls[b] @ ls[a])).real
        assert torch.norm(j_mat - j_lyap) / torch.norm(j_lyap) < 1e-10


def test_singular_and_invalid_povm() -> None:
    rho, drho = pauli_state(torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), n_qubits=1)
    z_setting = pauli_settings(1)[2:3]
    with pytest.raises(ValueError):
        povm_fisher(rho, drho, z_setting)

    rho0, drho0 = pauli_state(torch.zeros(3, dtype=torch.float64), n_qubits=1)
    bad_effects = pauli_settings(1)[0:1] * 0.9
    with pytest.raises(ValueError):
        povm_fisher(rho0, drho0, bad_effects)
