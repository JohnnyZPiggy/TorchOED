"""Tests for intrablock_analysis against dense full-model OLS."""

from __future__ import annotations

import pytest
import torch

from torchoed.analysis import intrablock_analysis

FANO = torch.tensor(
    [[0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]],
    dtype=torch.int64,
)


def test_intrablock_fano_ols_oracle() -> None:
    b, k = FANO.shape
    v = 7
    i = torch.arange(b, dtype=torch.float64)[:, None]
    j = torch.arange(k, dtype=torch.float64)[None, :]
    y = ((7.0 * i + 3.0 * j) % 11.0) + 0.25 * i * j

    res = intrablock_analysis(y, FANO, v)
    effects = res["effects"]
    ss_error = res["ss_error"]
    ss_treatments = res["ss_treatments"]
    assert isinstance(effects, torch.Tensor)
    assert isinstance(ss_error, torch.Tensor)
    assert isinstance(ss_treatments, torch.Tensor)
    assert res["df_treatments"] == v - 1
    assert res["df_blocks"] == b - 1
    assert res["df_error"] == b * k - b - v + 1

    n = b * k
    block_idx = torch.arange(b).repeat_interleave(k)
    treat_idx = FANO.reshape(-1)
    X_blocks = torch.cat(
        [torch.ones((n, 1), dtype=torch.float64), torch.nn.functional.one_hot(block_idx, b)[:, 1:].to(torch.float64)],
        dim=1,
    )
    X_full = torch.cat(
        [X_blocks, torch.nn.functional.one_hot(treat_idx, v)[:, 1:].to(torch.float64)],
        dim=1,
    )
    y_vec = y.reshape(-1)
    coef_blocks = torch.linalg.lstsq(X_blocks, y_vec).solution
    coef_full = torch.linalg.lstsq(X_full, y_vec).solution
    rss_blocks = (y_vec - X_blocks @ coef_blocks).square().sum()
    rss_full = (y_vec - X_full @ coef_full).square().sum()

    torch.testing.assert_close(ss_error, rss_full, rtol=1e-10, atol=0.0)
    torch.testing.assert_close(ss_treatments, rss_blocks - rss_full, rtol=1e-10, atol=0.0)
    torch.testing.assert_close(effects[1:] - effects[0], coef_full[b:], rtol=1e-10, atol=0.0)
    torch.testing.assert_close(effects.sum(), torch.tensor(0.0, dtype=torch.float64), rtol=0.0, atol=1e-12)


def test_intrablock_noise_free_and_validation() -> None:
    tau = torch.arange(7, dtype=torch.float64) - 3.0
    beta = torch.arange(7, dtype=torch.float64) * 0.5
    y = tau[FANO] + beta[:, None]

    res = intrablock_analysis(y, FANO, 7)
    effects = res["effects"]
    ss_error = res["ss_error"]
    assert isinstance(effects, torch.Tensor)
    assert isinstance(ss_error, torch.Tensor)
    torch.testing.assert_close(effects, tau, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(ss_error, torch.tensor(0.0, dtype=torch.float64), rtol=0.0, atol=1e-10)

    disconnected = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
    with pytest.raises(ValueError):
        intrablock_analysis(torch.zeros((2, 2), dtype=torch.float64), disconnected, 4)
