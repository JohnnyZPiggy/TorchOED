"""Tests for the P8 2-D Poisson sensor-placement example."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import time
import torch


def _load_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "p8_poisson_sensor_placement.py"
    spec = importlib.util.spec_from_file_location("p8_poisson_sensor_placement", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_p8_poisson_sensor_placement_example():
    mod = _load_example()
    t0 = time.perf_counter()
    res = mod.main(seed=0)
    elapsed = time.perf_counter() - t0

    assert elapsed < 20.0
    assert res["relaxed_psi"] >= res["top10_psi"] >= res["random_median_psi"]
    assert res["relaxed_gap"] <= 1e-6 * abs(res["relaxed_psi"])
    assert res["bounds_lower"] <= res["relaxed_psi"] <= res["bounds_upper"]

    u_mat, _, _ = mod.build_poisson_problem()
    idx = torch.tensor(res["top10_indices"], dtype=torch.long)
    u_sub = u_mat.index_select(1, idx)
    n = u_mat.shape[0]
    sigma = res["sigma"]
    dense_psi = float(
        torch.linalg.slogdet(torch.eye(n, dtype=torch.float64) + (1.0 / (sigma * sigma)) * (u_sub @ u_sub.T)).logabsdet
    )
    assert abs(dense_psi - res["top10_psi"]) <= 1e-9 * abs(dense_psi)
