"""G-based, score-first / verify-top deterministic k=2 VND."""
from .solvers.exchange import (
    _keep_top as _keep_top,
    _one_candidates as _one_candidates,
    _ordered_top as _ordered_top,
    _tolerance as _tolerance,
    _two_candidates as _two_candidates,
    _verified_information as _verified_information,
    k2_exchange as k2_exchange,
)
