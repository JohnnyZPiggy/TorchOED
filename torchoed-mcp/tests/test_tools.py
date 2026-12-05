import asyncio
import copy
import json
import math
from pathlib import Path

import pytest
import torch
import torchoed

from torchoed_mcp import server
from torchoed_mcp.tools import _features, _grid, _json, compare, evaluate, fit, generate, profile, studio

LEVELS = [3, 3]
MODEL = "quadratic"


@pytest.fixture(scope="module")
def sample():
    C = _grid(LEVELS)
    y = torch.randn(len(C), dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    return C, C.tolist(), y, y.tolist()


def test_direct_call_oracles_and_json(sample):
    C, runs, y, y_list = sample
    F = torchoed.polynomial_features(C, 2)

    r_gen = generate(LEVELS, MODEL, n=9, criterion="D", seed=0)
    expected_gen = torchoed.optimal_design(F, 9, criterion="D", generator=torch.Generator().manual_seed(0))
    assert r_gen == _json({**expected_gen, "runs": C[expected_gen["ids"]]})
    assert sorted(r_gen["runs"]) == sorted(runs)
    assert sorted(runs) == [[a, b] for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)]

    r_eval = evaluate(runs, MODEL)
    assert r_eval == _json(torchoed.design_diagnostics(F, torch.arange(len(runs))))

    designs = [list(range(9)), 7]
    r_cmp = compare(LEVELS, MODEL, designs, criterion="D", seed=0)
    expected_cmp = torchoed.compare_designs(
        F, [torch.arange(9, dtype=torch.int64), 7], criterion="D", generator=torch.Generator().manual_seed(0)
    )
    assert r_cmp == _json(expected_cmp)

    r_fit = fit(runs, y_list, MODEL)
    expected_fit = torchoed.fit_least_squares(F, y)
    assert r_fit == _json(expected_fit)

    at = [0.0, 0.0]
    grid = [-1.0, 0.0, 1.0]
    r_prof = profile(runs, y_list, MODEL, factor=0, at=at, grid=grid)
    expected_prof = torchoed.prediction_trace(
        expected_fit,
        lambda Z: _features(Z, MODEL),
        torch.tensor(at, dtype=torch.float64),
        0,
        torch.tensor(grid, dtype=torch.float64),
    )
    assert r_prof == _json(expected_prof)

    for result in (r_gen, r_eval, r_cmp, r_fit, r_prof):
        json.dumps(result, allow_nan=False)


def test_server_lists_six_tools():
    tools = asyncio.run(server.mcp.list_tools())
    assert {t.name for t in tools} == {"generate", "evaluate", "compare", "fit", "profile", "studio"}


def test_studio_replays_published_examples():
    from torchoed_studio.server import handle

    def close(a, b):
        if type(a) is float or type(b) is float:
            assert isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
        elif isinstance(a, dict) and isinstance(b, dict):
            assert a.keys() == b.keys()
            for k in a: close(a[k], b[k])
        elif isinstance(a, list) and isinstance(b, list):
            assert len(a) == len(b)
            for x, y in zip(a, b): close(x, y)
        else:
            assert type(a) is type(b) and a == b

    entries = json.loads((Path(__file__).resolve().parents[2] / 'studio/torchoed_studio/static/replay.json').read_text())
    assert len(entries) == 14
    for key, entry in entries.items():
        request = entry['request']
        original = copy.deepcopy(request)
        endpoint = key.split('/api/')[1]
        result = studio(endpoint, request)
        assert result == handle('/api/' + endpoint, copy.deepcopy(request))
        close(result, entry['response'])
        assert request == original
        json.dumps(result)
    with pytest.raises(ValueError, match='generate.*profile'):
        studio('delete', {})


def test_boundary_validation(sample):
    _, runs, _, _ = sample
    with pytest.raises(ValueError):
        evaluate(runs, "cubic")
    with pytest.raises(ValueError):
        generate([1, 3], MODEL, n=4)
    with pytest.raises(ValueError):
        generate(LEVELS, MODEL, n=6, criterion="E")
