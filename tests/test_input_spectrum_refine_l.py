"""Independent continuum sensitivity and section 245 spectrum references."""

import pytest
import torch

from torchoed import input_spectrum_refine
from torchoed.solvers import input_design


def test_l_continuum_sensitivity():
    rng = torch.Generator().manual_seed(245)
    b = torch.randn(2, dtype=torch.float64, generator=rng)
    f = .15 * torch.rand(2, dtype=b.dtype, generator=rng) - .075
    G = torch.randn(4, 4, dtype=b.dtype, generator=rng)
    M = G @ G.T + .1 * torch.eye(4, dtype=b.dtype)
    L = torch.randn(4, 2, dtype=b.dtype, generator=rng)
    Y = torch.linalg.solve(M, L)
    z = torch.exp(-1j * torch.linspace(0, torch.pi, 1_000_000, dtype=b.dtype))
    B, F = b[0] * z + b[1] * z**2, 1 + f[0] * z + f[1] * z**2
    gamma = torch.stack((z / F, z**2 / F, -z * B / F**2, -z**2 * B / F**2), dim=1)
    grid = float((gamma @ Y.to(gamma.dtype)).abs().square().sum(1).max())
    maximum, _ = input_design._continuum_max_d(b, f, Y @ Y.T)
    print(f"continuum maximum={maximum}, grid maximum={grid}")
    assert grid - 1e-12 <= maximum <= grid + 1e-9


@pytest.fixture
def oe_refine(monkeypatch):
    newton = input_design._oe_newton
    accepted = []

    def track(*args):
        proposal = newton(*args)
        accepted.append(proposal is not None)
        return proposal

    monkeypatch.setattr(input_design, "_oe_newton", track)
    b = torch.tensor([1.], dtype=torch.float64)
    f = b.new_tensor([-.8])

    def refine(**kwargs):
        accepted.clear()
        result = input_spectrum_refine(b, f, criterion="L", **kwargs)
        print(f"iterations={result['iterations']}, accepted Newton={sum(accepted)}, "
              f"bound={result['efficiency_bound']}, value={float(result['value'])}")
        return result

    return refine


@pytest.mark.parametrize(("omega_c", "omega", "value", "value_tol"), [
    (None, .214069067754297765, .139674179464395268, 1e-11),
    (.5, .196361766393379153, .658389881297751027, 1e-10),
])
def test_l_single_atom(omega_c, omega, value, value_tol, oe_refine):
    L = torch.eye(2, dtype=torch.float64) if omega_c is None else None
    result = oe_refine(L=L, omega_c=omega_c, tol=1e-10)
    index = result["weights"].argmax()
    assert result["weights"][index] >= 1 - 1e-6
    assert float(result["omegas"][index]) == pytest.approx(omega, abs=1e-6, rel=0)
    assert float(result["value"]) == pytest.approx(value, abs=value_tol, rel=0)
    assert 1 - 1e-10 <= result["efficiency_bound"] <= value / result["value"] + 1e-12


def test_l_singular_optimum(oe_refine):
    omegas = torch.tensor([0., 1.], dtype=torch.float64)
    start = {"omegas": omegas, "weights": omegas.new_tensor([.998, .002])}
    supplied = oe_refine(omega_c=0., start=start, max_iter=0)
    assert 0 < supplied["efficiency_bound"] <= 1 / supplied["value"] + 1e-12
    initial = oe_refine(omega_c=0., max_iter=0)
    result = oe_refine(omega_c=0., max_iter=200)
    assert initial["efficiency_bound"] <= result["efficiency_bound"] <= 1 / result["value"] + 1e-12
