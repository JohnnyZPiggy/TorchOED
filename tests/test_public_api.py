import torchoed

# Public names exported at 0.10.0 (main fc545c87). 1.0 hardening: names may be added, never silently removed.
FROZEN = (
    "efficient_rounding", "approximate_design", "residual_bootstrap", "fit_least_squares_batched",
    "d_max", "d_min", "d_target", "d_overall", "maximize_desirability", "predict_least_squares",
    "prediction_trace", "fit_reml", "predict_reml", "covering_array", "orthogonal_array",
    "fit_least_squares", "full_factorial", "ff2n", "definitive_screening", "plackett_burman",
    "central_composite", "box_behnken", "simplex_lattice", "simplex_centroid", "mixture_vertices",
    "lhs", "sobol", "space_filling_diagnostics", "fast_flexible_filling", "polynomial_features",
    "scheffe_features", "mixture_process_features", "effects_coding", "feasible_candidates",
    "jacobian_features", "minimum_aberration", "fractional_factorial",
    "fractional_factorial_generators", "fold_over", "word_length_pattern", "design_diagnostics",
    "compare_designs", "glm_power", "exact_information", "weighted_information", "d_optimality",
    "distinct_d_efficiency_bound", "a_optimality", "e_optimality", "c_optimality", "g_optimality",
    "v_optimality", "i_optimality", "fedorov_exchange", "round_and_polish", "score_two_swaps",
    "k2_exchange", "d_optimal_design", "optimal_design", "next_batch",
)


def test_frozen_public_names_remain_exported():
    assert set(FROZEN) <= set(torchoed.__all__)
    assert all(callable(getattr(torchoed, name)) for name in FROZEN)
