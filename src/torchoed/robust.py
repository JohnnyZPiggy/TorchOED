"""Robust and parameter-box design bounds (P9 gate §175–§176)."""

from .certificates.robust import (
    box_a_bound as box_a_bound,
    box_affine_bound as box_affine_bound,
    box_hessian_bounds as box_hessian_bounds,
    box_lower_bound as box_lower_bound,
)
from .solvers.maximin import box_maximin_design as box_maximin_design
