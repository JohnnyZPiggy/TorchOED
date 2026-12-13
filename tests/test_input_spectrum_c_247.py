"""Independent §247 Elfving spectrum references."""
import pytest
import torch

from torchoed import input_spectrum_refine
from torchoed.solvers.input_design import _elfving_c


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def test_singular_c_optimum():
    result = input_spectrum_refine(tensor([1]), tensor([-.8]), criterion="L", omega_c=0.,
        start={"omegas": tensor([0, 1]), "weights": tensor([.998, .002])}, max_iter=200, tol=1e-8)
    value = float(result["value"])
    assert value == pytest.approx(1., rel=0, abs=1e-8)
    assert 1 - 1e-8 <= result["efficiency_bound"] <= 1 / value + 1e-12
    print("singular", value, result["efficiency_bound"], result["iterations"])


@pytest.mark.parametrize("b,f,c,atoms,weights,reference", [
    ([1], [-.8], [-5/9, -25/81], [.224075285301819260], [1.], 320/6561),
    ([1, .5], [-1.5, .7], [5, 5, -37.5, -37.5], [.113984028553774108, .583528621627100930],
     [.963745122705723872, .0362548772942761284], .994350066974424633),
])
def test_elfving_c_references(b, f, c, atoms, weights, reference):
    result = _elfving_c(tensor(b), tensor(f), tensor(c), tensor([0., torch.pi]), 1., 1e-10, 200)
    keep = result["weights"] >= 1e-6
    value = float(result["value"])
    print(value, result["efficiency_bound"], result["iterations"], result["omegas"], result["weights"])
    assert value == pytest.approx(reference, rel=0, abs=1e-8)
    assert result["efficiency_bound"] <= reference / value + 1e-12
    if len(atoms) == 1:
        assert result["efficiency_bound"] >= 1 - 1e-6
    torch.testing.assert_close(result["omegas"][keep], tensor(atoms), atol=1e-6, rtol=0)
    torch.testing.assert_close(result["weights"][keep], tensor(weights), atol=1e-6, rtol=0)
