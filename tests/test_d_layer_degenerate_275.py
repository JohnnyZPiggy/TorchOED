"""Tests of d_optimal_layer at degenerate optima and one-sided regimes (P12 gate §275)."""
import math, torch
from torchoed.solvers.differentiable import d_optimal_layer

D = torch.float64


def _features_b(t: torch.Tensor) -> torch.Tensor:
    s = (1.0 + t) / math.sqrt(2.0)
    return torch.stack([torch.tensor([1.0, 0.0], dtype=D), torch.tensor([0.0, 1.0], dtype=D), torch.stack([s, s])])


def _features_a(tv: float) -> torch.Tensor:
    return torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0 + tv * tv * math.sin(math.log(abs(tv))), tv]], dtype=D)


def test_d_optimal_layer_degenerate_275b() -> None:
    for tv in (0.0, 1e-8):
        out = d_optimal_layer(_features_b(torch.tensor(tv, dtype=D, requires_grad=True)))
        assert out["certified"] is False and out["information"].requires_grad is False
        if tv == 0.0:
            assert torch.allclose(out["information"], 0.5 * torch.eye(2, dtype=D), atol=1e-12, rtol=0.0)
    t = torch.tensor(0.1, dtype=D, requires_grad=True)
    out = d_optimal_layer(_features_b(t))
    M = out["information"]
    assert out["certified"] is True
    assert abs(float(M[0, 0].item()) - 14641.0 / 28400.0) <= 1e-9 and abs(float(M[0, 1].item()) - 2541.0 / 28400.0) <= 1e-9
    assert abs(torch.autograd.grad(M[0, 0], t, retain_graph=True)[0].item() - 0.27723665939297776) <= 1e-7
    assert abs(torch.autograd.grad(M[0, 1], t)[0].item() - 0.8227633406070225) <= 1e-7
    t_pos = torch.tensor(0.01, dtype=D, requires_grad=True)
    out_pos = d_optimal_layer(_features_b(t_pos))
    assert out_pos["certified"] is True and abs(torch.autograd.grad(out_pos["information"][0, 1], t_pos)[0].item() - 0.9717213620973678) <= 1e-7
    t_neg = torch.tensor(-0.1, dtype=D, requires_grad=True)
    out_neg = d_optimal_layer(_features_b(t_neg))
    assert out_neg["certified"] is True and abs(torch.autograd.grad(out_neg["information"][0, 1], t_neg)[0].item()) <= 1e-12


def test_d_optimal_layer_no_directional_derivative_275a() -> None:
    t1, t2 = math.exp(0.5 * math.pi - 2.0 * math.pi), math.exp(-0.5 * math.pi - 2.0 * math.pi)
    assert abs(float(d_optimal_layer(_features_a(t1))["information"][0, 1].item()) / t1 - 0.50004034975879) <= 1e-6
    assert abs(float(d_optimal_layer(_features_a(t2))["information"][0, 1].item()) / t2) <= 1e-9


def test_d_optimal_layer_rounded_zero_gap_is_not_certified(monkeypatch) -> None:
    import torchoed.solvers.differentiable as layer
    F = _features_b(torch.tensor(0.0, dtype=D))
    for z in (1e-16, 1e-13, 1e-9):
        w = torch.tensor([(1 - z) / 2, (1 - z) / 2, z], dtype=D)
        monkeypatch.setattr(layer, "approximate_design", lambda *a, **k: {"weights": w})
        assert d_optimal_layer(F)["certified"] is False
