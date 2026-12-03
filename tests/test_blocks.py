"""Tests for incomplete block design diagnostics and cyclic constructions."""

from __future__ import annotations

import math

import pytest
import torch

from torchoed.blocks import block_design, block_design_diagnostics, cyclic_block_design


def test_cyclic_bibd_oracles() -> None:
    fano = cyclic_block_design(7, [[0, 1, 3]])
    assert fano.dtype == torch.int64
    assert fano.shape == (7, 3)
    assert fano[0].tolist() == [0, 1, 3]
    assert fano[-1].tolist() == [6, 0, 2]

    cases = [
        (7, [[0, 1, 3]], 7 / 9),
        (13, [[0, 1, 3, 9]], 13 / 16),
        (11, [[1, 3, 4, 5, 9]], 22 / 25),
    ]
    for v, init, expected in cases:
        design = cyclic_block_design(v, init)
        diag = block_design_diagnostics(design, v)
        assert diag["is_bibd"] is True
        assert diag["connected"] is True
        eff = diag["efficiency_factors"]
        assert isinstance(eff, torch.Tensor)
        assert torch.allclose(eff, torch.full((v - 1,), expected, dtype=torch.float64), atol=1e-12)
        assert math.isclose(float(diag["A_efficiency"]), expected, abs_tol=1e-12)
        assert math.isclose(float(diag["D_efficiency"]), expected, abs_tol=1e-12)
        assert math.isclose(float(diag["E_efficiency"]), expected, abs_tol=1e-12)


def test_non_bibd_cyclic_independent_oracles() -> None:
    v = 6
    design = cyclic_block_design(v, [[0, 1, 2]])
    diag = block_design_diagnostics(design, v)
    assert diag["is_bibd"] is False
    assert diag["connected"] is True

    C = diag["C"]
    replications = diag["replications"]
    assert isinstance(C, torch.Tensor)
    assert isinstance(replications, torch.Tensor)
    r = float(replications[0].item())
    a_oracle = (v - 1) / (r * torch.trace(torch.linalg.pinv(C)).item())
    assert math.isclose(float(diag["A_efficiency"]), a_oracle, rel_tol=1e-12)

    R = torch.diag(replications.to(torch.float64))
    eigvals = torch.linalg.eigvals(torch.linalg.pinv(R) @ C)
    moduli = eigvals.abs()
    keep = torch.argsort(moduli)[1:]
    mu_oracle = eigvals[keep].real
    d_oracle = float(torch.prod(mu_oracle).item() ** (1.0 / (v - 1)))
    assert math.isclose(float(diag["D_efficiency"]), d_oracle, rel_tol=1e-10)


def test_complete_disconnected_and_validation() -> None:
    complete = torch.arange(4, dtype=torch.int64).repeat(3, 1)
    diag_c = block_design_diagnostics(complete, 4)
    eff_c = diag_c["efficiency_factors"]
    assert isinstance(eff_c, torch.Tensor)
    assert torch.allclose(eff_c, torch.ones(3, dtype=torch.float64), atol=1e-12)

    disconnected = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
    diag_d = block_design_diagnostics(disconnected, 4)
    assert diag_d["connected"] is False
    assert diag_d["A_efficiency"] == 0.0
    assert diag_d["D_efficiency"] == 0.0
    assert diag_d["E_efficiency"] == 0.0

    with pytest.raises(ValueError):
        block_design_diagnostics(torch.tensor([[0, 4], [1, 2]], dtype=torch.int64), 4)


def test_block_design_bibd_oracles() -> None:
    res7 = block_design(7, 7, 3, generator=torch.Generator().manual_seed(0))
    design7 = res7["design"]
    diag7 = res7["diagnostics"]
    assert isinstance(design7, torch.Tensor) and design7.shape == (7, 3)
    assert isinstance(diag7, dict) and diag7["is_bibd"] is True
    assert math.isclose(float(diag7["A_efficiency"]), 7 / 9, abs_tol=1e-12)

    res9 = block_design(9, 12, 3, generator=torch.Generator().manual_seed(0))
    diag9 = res9["diagnostics"]
    assert isinstance(diag9, dict) and diag9["is_bibd"] is True
    assert math.isclose(float(diag9["A_efficiency"]), 3 / 4, abs_tol=1e-12)

    with pytest.raises(ValueError):
        block_design(4, 2, 1)
    with pytest.raises(ValueError):
        block_design(4, 0, 2)
