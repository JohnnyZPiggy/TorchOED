"""Independent §242 polynomial certificate and reproduction checks."""
import pytest
import torch

from torchoed import input_spectrum_design

ATOMS = torch.tensor([0.360897050710683321, 0.565996944271211740], dtype=torch.float64)
REFERENCE = 17.9466081032323225


def _atoms(omega):
    z = torch.cos(omega) - 1j * torch.sin(omega)
    F = 1 - 1.5 * z + .7 * z**2
    B = z + .5 * z**2
    gamma = torch.stack((z / F, z**2 / F, -z * B / F**2, -z**2 * B / F**2), dim=1)
    return gamma.real[:, :, None] * gamma.real[:, None, :] + gamma.imag[:, :, None] * gamma.imag[:, None, :]


def test_section_242_polynomial_oracle():
    M = _atoms(ATOMS).mean(dim=0)
    assert float(torch.linalg.slogdet(M).logabsdet) == pytest.approx(REFERENCE, rel=0, abs=1e-11)
    inverse = torch.linalg.inv(M)
    omega = torch.linspace(0, torch.pi, 20_001, dtype=torch.float64)
    assert float((_atoms(omega) * inverse).sum(dim=(1, 2)).max()) <= 4 + 1e-9
    torch.testing.assert_close((_atoms(ATOMS) * inverse).sum(dim=(1, 2)), torch.full_like(ATOMS, 4), rtol=0, atol=1e-9)
    small = omega[::200]
    c = small.cos()
    d = (_atoms(small) * inverse).sum(dim=(1, 2))
    D = 2.34 - 5.1 * c + 2.8 * c.square()
    rhs = 31.36 * (c[:, None] - ATOMS.cos()).square().prod(dim=1)
    torch.testing.assert_close(D.square() * (4 - d), rhs, rtol=1e-8, atol=1e-10)


def test_section_242_support_grid_solver():
    omega = torch.cat((torch.linspace(0, torch.pi, 51, dtype=torch.float64), ATOMS)).sort().values
    result = input_spectrum_design(ATOMS.new_tensor([1, .5]), ATOMS.new_tensor([-1.5, .7]),
                                   omegas=omega, criterion="D", tol=1e-9, max_iter=200_000)
    M = (result["weights"][:, None, None] * _atoms(omega)).sum(dim=0)
    efficiency = float(((torch.linalg.slogdet(M).logabsdet - REFERENCE) / 4).exp())
    top_omegas = omega[result["weights"].topk(2).indices].sort().values
    print(efficiency, top_omegas.tolist(), result["efficiency_bound"], result["iterations"])
    assert efficiency >= 1 - 1e-6
    assert torch.equal(top_omegas, ATOMS)
    assert result["efficiency_bound"] <= efficiency + 1e-9
