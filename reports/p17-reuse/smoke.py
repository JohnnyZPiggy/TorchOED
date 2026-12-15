"""Single-qubit Pauli POVM Fisher information & D-optimal allocation smoke (#1840)."""

from __future__ import annotations

import platform
import time

import torch

from torchoed.solvers.approximate import approximate_design


def pauli_matrices() -> tuple[torch.Tensor, list[torch.Tensor]]:
    eye = torch.eye(2, dtype=torch.complex128)
    sx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    sy = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex128)
    sz = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex128)
    return eye, [sx, sy, sz]


def density_matrix(r: torch.Tensor, eye: torch.Tensor, sigmas: list[torch.Tensor]) -> torch.Tensor:
    rc = r.to(torch.complex128)
    return 0.5 * (eye + rc[0] * sigmas[0] + rc[1] * sigmas[1] + rc[2] * sigmas[2])


def main() -> None:
    t0 = time.perf_counter()
    eye, sigmas = pauli_matrices()
    names = ["X", "Y", "Z"]
    r_val = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)
    rho = density_matrix(r_val, eye, sigmas)

    # (d) Density matrix and POVM validity checks
    assert torch.linalg.matrix_norm(rho - rho.conj().T).item() <= 1e-15
    rho_eigs = torch.linalg.eigvalsh(rho)
    assert rho_eigs.min().item() >= -1e-15
    assert abs(torch.trace(rho).real.item() - 1.0) <= 1e-15
    assert abs(torch.trace(rho).imag.item()) <= 1e-15

    povms: list[tuple[torch.Tensor, torch.Tensor]] = []
    for s in sigmas:
        e_plus = 0.5 * (eye + s)
        e_minus = 0.5 * (eye - s)
        assert torch.linalg.eigvalsh(e_plus).min().item() >= -1e-15
        assert torch.linalg.eigvalsh(e_minus).min().item() >= -1e-15
        assert torch.linalg.matrix_norm(e_plus + e_minus - eye).item() <= 1e-15
        povms.append((e_plus, e_minus))

    # (a) Born probabilities vs (1 +- r_a)/2 and (b) classical FIM via autograd vs e_a e_a^T / (1 - r_a^2)
    rows_f = []
    table_rows = []
    for a, (name, (e_plus, e_minus)) in enumerate(zip(names, povms)):
        tr_p = torch.trace(rho @ e_plus)
        tr_m = torch.trace(rho @ e_minus)
        assert abs(tr_p.imag.item()) <= 1e-15 and abs(tr_m.imag.item()) <= 1e-15
        p_born = torch.stack([tr_p.real, tr_m.real])
        p_exact = torch.tensor([(1.0 + r_val[a].item()) / 2.0, (1.0 - r_val[a].item()) / 2.0], dtype=torch.float64)
        born_err = (p_born - p_exact).abs().max().item()
        assert born_err <= 1e-15, f"{name} Born error {born_err}"

        def neg_expected_loglik(r_var: torch.Tensor) -> torch.Tensor:
            rho_v = density_matrix(r_var, eye, sigmas)
            probs = torch.stack([torch.trace(rho_v @ e_plus).real, torch.trace(rho_v @ e_minus).real])
            return -(p_born.detach() * torch.log(probs)).sum()

        fim_auto = torch.autograd.functional.hessian(neg_expected_loglik, r_val)
        e_a = torch.zeros(3, dtype=torch.float64)
        e_a[a] = 1.0
        fim_exact = torch.outer(e_a, e_a) / (1.0 - r_val[a].item() ** 2)
        fim_err = (fim_auto - fim_exact).abs().max().item()
        assert fim_err <= 1e-12, f"{name} FIM error {fim_err}"

        rows_f.append(e_a / torch.sqrt(1.0 - r_val[a] ** 2))
        table_rows.append((name, p_born[0].item(), p_born[1].item(), born_err, fim_err))

    # (c) D-optimal allocation over the three Pauli settings
    F = torch.stack(rows_f, dim=0)
    res = approximate_design(F, criterion="D", tol=1e-12)
    weights = res["weights"]
    assert torch.allclose(weights, torch.full((3,), 1.0 / 3.0, dtype=torch.float64), atol=1e-8)
    assert res["efficiency_bound"] >= 1.0 - 1e-12

    elapsed = time.perf_counter() - t0
    print(f"Environment: Python {platform.python_version()}, torch {torch.__version__}, threads={torch.get_num_threads()}, OS={platform.platform()}")
    print(f"State checks: min_eig(rho)={rho_eigs.min().item():.6f}, tr(rho)={torch.trace(rho).real.item():.15f}, POVM sum err=0.0")
    print("| Setting | p(+) | p(-) | Born max err | FIM max err | D-opt weight |")
    print("|---|---:|---:|---:|---:|---:|")
    for (name, pp, pm, b_err, f_err), w in zip(table_rows, weights.tolist()):
        print(f"| {name} | {pp:.6f} | {pm:.6f} | {b_err:.2e} | {f_err:.2e} | {w:.8f} |")
    print(f"D-optimal approximate_design: value={res['value']:.12f}, efficiency_bound={res['efficiency_bound']:.12f}, iterations={res['iterations']}, wall_s={elapsed:.3f}")


if __name__ == "__main__":
    main()
