"""Verify exponential-decay continuum certificates against §235–236."""
import pytest
import torch

from torchoed.certificates.robust import expdecay_efficiency_certificate

FIXTURES = (
    ([0., .402359478108525], [.5, .5], 1., 5.),
    ([0., .254034, 1.], [.447541, .329455, .223004], .5, 4.),
    ([0., .063623959622229, .273828504514910, .899756997948185],
     [.420109062238902, .301914206350974, .148465674098937, .129511057311187], 1., 20.),
)
EXIT = (
    ([0., .232088419035683, 1.], [.457570413423764, .345080002267135, .197349584309102], 1., 5., .787540590680549),
    (*FIXTURES[2], .690911796668888),
    ([0., .254034126020173, 1.], [.447540980068453, .329455343898600, .223003676032947], .5, 4., .778658996106870),
)


def tensors(values):
    return [torch.tensor(v, dtype=torch.float64) for v in values]


@pytest.mark.parametrize(("index", "coordinate", "leaves", "lower", "upper"), [
    (0, "b", 19, .731418066532, .731418964984),
    (0, "log", 19, .731418510615, .731418964984),
    (1, "b", 27, .778657804585, .778658639995),
    (1, "log", 32, .778657702733, .778658639995),
])
def test_section_236_reference(index, coordinate, leaves, lower, upper):
    xs, weights, lo, hi = FIXTURES[index]
    x, w = tensors((xs, weights))
    result = expdecay_efficiency_certificate(x, w, lo, hi, coordinate=coordinate)
    assert result["leaves"] == leaves
    assert result["lower"] == pytest.approx(lower, abs=1e-11, rel=0)
    assert result["upper"] == pytest.approx(upper, abs=1e-11, rel=0)


@pytest.mark.parametrize("fixture", FIXTURES)
def test_independent_geometric_grid(fixture):
    xs, weights, lo, hi = fixture
    x, w, endpoints = tensors((xs, weights, [lo, hi]))
    grid = torch.linspace(*endpoints.log(), 200_001, dtype=x.dtype).exp()
    grid[0], grid[-1] = lo, hi
    decay = (-grid[:, None] * x).exp()
    F = torch.stack((decay, -x * decay), dim=-1)
    M = F.mT @ (w[:, None] * F)
    t = grid.reciprocal().clamp_max(1)
    minimum = float((torch.linalg.det(M).sqrt() * 2 * (grid * t).exp() / t).min())
    result = expdecay_efficiency_certificate(x, w, lo, hi)
    assert result["lower"] <= minimum + 1e-12 <= result["upper"] + 2e-12


@pytest.mark.parametrize("fixture", EXIT)
def test_section_235_exit_certificate(fixture):
    xs, weights, lo, hi, reference = fixture
    x, w = tensors((xs, weights))
    for coordinate in ("b", "log"):
        result = expdecay_efficiency_certificate(x, w, lo, hi, coordinate=coordinate)
        print(lo, hi, coordinate, result, reference)
        if coordinate == "b":
            assert result["lower"] >= reference - 1e-6
