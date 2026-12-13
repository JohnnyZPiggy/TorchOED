"""Independent Michaelis–Menten continuum and §234 reference checks."""
import pytest
import torch

from torchoed.certificates.robust import mm_efficiency_certificate


REFERENCES = (
    ([.402699747849277, 1], [.5, .5], 1., 10., .977990429626227),
    ([.137048884039105, .256883876759608, 1], [.294847597227871, .214309047245979, .490843355526151], .1, 1., .839248108154533),
    ([.097841766391153, .462728477573223, 1], [.235221153036610, .320661131768562, .444117715194828], .1, 10., .794550302225656),
)


@pytest.mark.parametrize(("index", "coordinate", "leaves", "lower", "upper"), [
    (0, "log", 16, .977989958927, .977990429626),
    (0, "K", 24, .977989858192, .977990429626),
    (2, "log", 52, .794549490864, .794550302226),
    (2, "K", 72, .794549445351, .794550302226),
])
def test_section_234_expected_certificate(index, coordinate, leaves, lower, upper):
    x, w, lo, hi, _ = REFERENCES[index]
    x, w = torch.tensor(x, dtype=torch.float64), torch.tensor(w, dtype=torch.float64)
    result = mm_efficiency_certificate(x, w, lo, hi, coordinate=coordinate)
    assert result["leaves"] == leaves
    assert result["lower"] == pytest.approx(lower, rel=0, abs=1e-11)
    assert result["upper"] == pytest.approx(upper, rel=0, abs=1e-11)


@pytest.mark.parametrize("index", range(3))
def test_section_231_continuum_and_exit(index):
    x, w, lo, hi, reference = REFERENCES[index]
    x, w = torch.tensor(x, dtype=torch.float64), torch.tensor(w, dtype=torch.float64)
    K = torch.linspace(x.new_tensor(lo).log(), x.new_tensor(hi).log(), 200_001, dtype=x.dtype).exp()
    K[0], K[-1] = lo, hi
    f = torch.stack((x / (K[:, None] + x), -x / (K[:, None] + x).square()), dim=-1)
    M = f.mT @ (w[:, None] * f)
    minimum = float((8 * K * (K + 1).pow(3) * torch.linalg.det(M).sqrt()).min())
    result = mm_efficiency_certificate(x, w, lo, hi)
    print(lo, hi, result, reference, minimum)
    assert result["lower"] <= minimum + 1e-12
    assert minimum <= result["upper"] + 1e-12
    assert result["lower"] >= reference - 1e-6
