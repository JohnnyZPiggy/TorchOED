"""Stateless JSON tools wrapping public torchoed functions."""

from __future__ import annotations

import json
import math
from typing import Any

import torch
from torchoed_studio.server import handle
from torchoed import (
    compare_designs,
    design_diagnostics,
    fit_least_squares,
    full_factorial,
    optimal_design,
    polynomial_features,
    prediction_trace,
)

_MODELS = {"linear": 1, "quadratic": 2}
_CRITERIA = {"D", "A", "I"}
STUDIO_ENDPOINTS = ("generate", "evaluate", "compare", "export", "import", "fit", "profile", "pareto")


def studio(endpoint: str, body: dict[str, Any]) -> dict[str, Any] | str:
    """Run one TorchOED Studio step (same JSON as the Studio HTTP API /api/<endpoint>)."""
    if endpoint not in STUDIO_ENDPOINTS:
        raise ValueError(f"endpoint must be one of {STUDIO_ENDPOINTS}, got {endpoint!r}")
    return handle("/api/" + endpoint, json.loads(json.dumps(body)))


def _f64(data: Any) -> torch.Tensor:
    return torch.tensor(data, dtype=torch.float64)


def _check_criterion(criterion: str) -> None:
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {sorted(_CRITERIA)}, got {criterion!r}")


def _grid(levels: list[int]) -> torch.Tensor:
    if not isinstance(levels, list) or not levels or any(isinstance(q, bool) or not isinstance(q, int) or q < 2 for q in levels):
        raise ValueError("levels must be a non-empty list of ints >= 2")
    raw = full_factorial(levels).to(torch.float64)
    denom = torch.tensor(levels, dtype=torch.float64) - 1.0
    return 2.0 * raw / denom - 1.0


def _features(X: torch.Tensor, model: str) -> torch.Tensor:
    if model not in _MODELS:
        raise ValueError(f"model must be one of {sorted(_MODELS)}, got {model!r}")
    return polynomial_features(X, _MODELS[model])


def _json(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return _json(obj.tolist())
    if isinstance(obj, dict):
        return {k: _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, (bool, int, str)) or obj is None:
        return obj
    raise TypeError(f"unsupported JSON value type: {type(obj).__name__}")


def generate(levels: list[int], model: str, n: int, criterion: str = "D", seed: int = 0) -> dict[str, Any]:
    """Generate an optimal design on a coded [-1, 1] full-factorial grid."""
    _check_criterion(criterion)
    C = _grid(levels)
    r = optimal_design(_features(C, model), n, criterion=criterion, generator=torch.Generator().manual_seed(seed))
    return _json({**r, "runs": C[r["ids"]]})


def evaluate(runs: list[list[float]], model: str) -> dict[str, Any]:
    """Evaluate design diagnostics for coded design runs."""
    F = _features(_f64(runs), model)
    return _json(design_diagnostics(F, torch.arange(len(runs))))


def compare(levels: list[int], model: str, designs: list[list[int] | int], criterion: str = "D", seed: int = 0) -> dict[str, Any]:
    """Compare candidate designs or run sizes on a coded full-factorial grid."""
    _check_criterion(criterion)
    parsed = [d if isinstance(d, int) and not isinstance(d, bool) else torch.tensor(d, dtype=torch.int64) for d in designs]
    return _json(compare_designs(_features(_grid(levels), model), parsed, criterion=criterion, generator=torch.Generator().manual_seed(seed)))


def fit(runs: list[list[float]], y: list[float], model: str) -> dict[str, Any]:
    """Fit an ordinary least-squares model to coded runs and responses."""
    return _json(fit_least_squares(_features(_f64(runs), model), _f64(y)))


def profile(runs: list[list[float]], y: list[float], model: str, factor: int, at: list[float], grid: list[float]) -> dict[str, Any]:
    """Compute a 1D prediction profile along one factor from a least-squares fit."""
    fitted = fit_least_squares(_features(_f64(runs), model), _f64(y))
    return _json(prediction_trace(fitted, lambda Z: _features(Z, model), _f64(at), factor, _f64(grid)))
