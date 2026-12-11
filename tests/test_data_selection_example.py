"""Tests for the P10 ML data-selection example."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import time
import torch


def _load_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "data_selection.py"
    spec = importlib.util.spec_from_file_location("data_selection", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _psi_d(x: torch.Tensor, idx: list[int], ridge: float) -> float:
    xs = x[torch.tensor(idx, dtype=torch.int64)]
    eye = torch.eye(x.shape[1], dtype=torch.float64)
    return float(torch.linalg.slogdet(eye + (xs.T @ xs) / ridge).logabsdet.item())


def test_data_selection_example():
    mod = _load_example()
    t0 = time.perf_counter()
    res = mod.main(seed=0)
    assert time.perf_counter() - t0 < 20.0

    x, _, _, _ = mod.make_problem(seed=0)
    n, k, ridge = res["N"], res["k"], res["ridge"]
    methods = res["methods"]

    for name in ("select_subset_D", "select_subset_V", "dpp_map", "dpp_sample", "k_center"):
        idx = methods[name]["indices"]
        assert len(idx) == k and len(set(idx)) == k and all(0 <= i < n for i in idx)
        assert abs(_psi_d(x, idx, ridge) - methods[name]["psi_d"]) <= 1e-10
        assert math.isfinite(methods[name]["test_mse"])

    draws = methods["random_median"]["draws"]
    assert len(draws) == 20
    for idx in draws:
        assert len(idx) == k and len(set(idx)) == k and all(0 <= i < n for i in idx)
    rand_med = float(torch.tensor([_psi_d(x, idx, ridge) for idx in draws], dtype=torch.float64).median().item())
    assert abs(rand_med - methods["random_median"]["psi_d"]) <= 1e-10
    assert math.isfinite(methods["random_median"]["test_mse"])

    assert methods["select_subset_D"]["psi_d"] >= methods["random_median"]["psi_d"]
    assert methods["select_subset_D"]["psi_d"] >= methods["dpp_sample"]["psi_d"]
    assert res["dpp_map_log_det"] <= res["dpp_map_log_upper"]
