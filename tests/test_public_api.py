import torchoed

# Public names exported at 0.11.0 (main f5eb23ea). 1.0 hardening: names may be added, never silently removed.
FROZEN = (
    "efficient_rounding", "approximate_design", "residual_bootstrap", "fit_least_squares_batched", "d_max", "d_min",
    "d_target", "d_overall", "maximize_desirability", "predict_least_squares", "prediction_trace", "fit_reml",
    "predict_reml", "covering_array", "orthogonal_array", "fit_least_squares", "full_factorial", "ff2n",
    "definitive_screening", "plackett_burman", "central_composite", "box_behnken", "simplex_lattice", "simplex_centroid",
    "mixture_vertices", "lhs", "sobol", "space_filling_diagnostics", "fast_flexible_filling", "polynomial_features",
    "scheffe_features", "mixture_process_features", "effects_coding", "feasible_candidates", "jacobian_features", "minimum_aberration",
    "fractional_factorial", "fractional_factorial_generators", "fold_over", "word_length_pattern", "design_diagnostics", "compare_designs",
    "glm_power", "exact_information", "weighted_information", "d_optimality", "distinct_d_efficiency_bound", "a_optimality",
    "e_optimality", "c_optimality", "g_optimality", "v_optimality", "i_optimality", "fedorov_exchange",
    "round_and_polish", "score_two_swaps", "k2_exchange", "d_optimal_design", "optimal_design", "next_batch",
    "evaluation_subset", "evaluation_estimate", "maximin_rounding", "maximin_design", "maximin_certificate", "evsi",
    "gaussian_evsi", "block_design_diagnostics", "cyclic_block_design", "williams_design", "carryover_counts", "intrablock_analysis",
    "box_certificate", "ball_certificate", "simplex_certificate", "mnl_information", "maxdiff_information", "choice_error",
    "continuous_design", "choice_design", "information_batch", "alpha_design", "linear_gaussian_eig", "greedy_eig_design",
    "nmc_eig", "pce_eig", "posterior_eig_bound", "marginal_eig_bound", "gradient_design", "box_lower_bound",
    "box_hessian_bounds", "e_optimal_design", "kiefer_certificate", "screen_d", "screen_maximin", "screen_kiefer",
    "screen_e", "kiefer_design", "kl_robust_design", "policy_eig_bounds", "box_affine_bound", "sensor_placement",
    "spce_policy_design", "sensor_logdet_bounds", "sensor_gap_bound", "infonce_eig_bound", "nwj_eig_bound", "box_maximin_design",
    "d_optimal_layer", "linear_optimal_layer", "linear_newton_finish", "entropic_d_layer", "entropic_linear_layer", "mm_efficiency_certificate",
    "expdecay_efficiency_certificate", "sampling_time_design", "sensor_round", "infonce_policy_design", "population_fim", "sensor_a_certificate",
    "power_means", "power_proportions", "cohen_h", "group_sequential_bounds", "group_sequential_power", "group_sequential_inflation",
    "regret_robust_design", "sensor_a_placement", "box_a_bound", "input_spectrum_design", "input_spectrum_refine", "block_randomization",
    "stratified_randomization", "select_subset", "wasserstein_nature", "wasserstein_robust_design", "msprt_tau2", "always_valid_test",
    "population_design", "always_valid_bernoulli", "ancova_power", "cuped_estimate", "dpp_batch", "group_sequential_futility",
    "always_valid_bernoulli_plan", "always_valid_ttest",
)


def test_frozen_public_names_remain_exported():
    assert set(FROZEN) <= set(torchoed.__all__)
    assert all(callable(getattr(torchoed, name)) for name in FROZEN)
