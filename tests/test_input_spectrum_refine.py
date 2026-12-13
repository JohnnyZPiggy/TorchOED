"""Independent continuum maximum and §244 spectrum references."""
import pytest
import torch
from torchoed import input_spectrum_refine
from torchoed.solvers import input_design


def test_continuum_sensitivity():
    rng = torch.Generator().manual_seed(244)
    b = torch.randn(2, dtype=torch.float64, generator=rng)
    f = .15 * torch.rand(2, dtype=b.dtype, generator=rng) - .075
    G = torch.randn(4, 4, dtype=b.dtype, generator=rng)
    A = G @ G.T + .1 * torch.eye(4, dtype=b.dtype)
    z = torch.exp(-1j * torch.linspace(0, torch.pi, 1_000_000, dtype=b.dtype))
    B, F = b[0] * z + b[1] * z**2, 1 + f[0] * z + f[1] * z**2
    g = torch.stack((z / F, z**2 / F, -z * B / F**2, -z**2 * B / F**2), dim=1)
    grid = float((g.conj() * (g @ A.to(g.dtype))).sum(1).real.max())
    maximum, _ = input_design._continuum_max_d(b, f, A)
    assert grid - 1e-12 <= maximum <= grid + 1e-9


@pytest.mark.parametrize(("b", "f", "atoms", "value", "tol"), [
    ([1.], [-.8], [.12883041208856227], 7.6262666929630774, 1e-10),
    ([1., .5], [-1.5, .7], [.360897050710683321, .565996944271211740], 17.9466081032323225, 1e-12),
])
def test_closed_form_refinement(b, f, atoms, value, tol, monkeypatch):
    ref = torch.tensor(atoms, dtype=torch.float64)
    newton, accepted = input_design._oe_newton, []
    def track(*args):
        proposal = newton(*args)
        accepted.append(proposal is not None)
        return proposal
    monkeypatch.setattr(input_design, "_oe_newton", track)
    result = input_spectrum_refine(ref.new_tensor(b), ref.new_tensor(f), tol=tol)
    w = result["weights"]
    keep = w >= 1e-6
    print(result["iterations"], sum(accepted), result["efficiency_bound"], float(result["value"]))
    torch.testing.assert_close(result["omegas"][keep], ref, rtol=0, atol=1e-5)
    torch.testing.assert_close(w[keep], ref.new_full(ref.shape, 1 / len(ref)), rtol=0, atol=1e-6 if len(ref) == 1 else 1e-5)
    assert float(result["value"]) == pytest.approx(value, abs=1e-9 if len(ref) == 1 else 1e-10, rel=0)
    assert result["efficiency_bound"] >= 1 - tol
    assert result["efficiency_bound"] <= ((result["value"] - value) / (len(b) + len(f))).exp() + 1e-12
