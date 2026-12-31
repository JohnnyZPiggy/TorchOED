"""Torch-only M1 constructors and polynomial features; CPU acceptance only."""

__version__ = "0.12.0"

from .approximate import approximate_design, e_optimal_design, efficient_rounding, maximin_certificate, maximin_design, maximin_rounding
from .analysis import residual_bootstrap, fit_least_squares_batched, d_max, d_min, d_target, d_overall, maximize_desirability, fit_least_squares, fit_reml, predict_reml, predict_least_squares, prediction_trace, intrablock_analysis
from .blocks import alpha_design, block_design_diagnostics, cyclic_block_design
from .crossover import williams_design, carryover_counts
from .factorial import (
    covering_array, orthogonal_array, box_behnken, central_composite, definitive_screening, ff2n, fold_over, fractional_factorial,
    minimum_aberration, fractional_factorial_generators, full_factorial, plackett_burman, simplex_centroid, mixture_vertices, simplex_lattice, word_length_pattern,
)
from .features import mixture_process_features, scheffe_features, polynomial_features, effects_coding, feasible_candidates, jacobian_features
from .sampling import lhs, sobol, space_filling_diagnostics, fast_flexible_filling
from .information import compare_designs, design_diagnostics, exact_information, weighted_information, glm_power
from .criteria import distinct_d_efficiency_bound, d_optimality, a_optimality, e_optimality, c_optimality, g_optimality, v_optimality, i_optimality, evsi, gaussian_evsi
from .criteria.kiefer import kiefer_certificate
from .certificates.screening import screen_d, screen_e, screen_kiefer, screen_maximin
from .exchange import fedorov_exchange, round_and_polish
from .two_swap import score_two_swaps
from .k2_exchange import k2_exchange
from .d_optimal_design import d_optimal_design, optimal_design, next_batch, information_batch

__all__ = ["evaluation_subset", "evaluation_estimate", "maximin_rounding", "maximin_design", "maximin_certificate", "efficient_rounding", "approximate_design", "residual_bootstrap", "fit_least_squares_batched", "d_max", "d_min", "d_target", "d_overall", "maximize_desirability", "predict_least_squares", "prediction_trace", "fit_reml", "predict_reml", "covering_array", "orthogonal_array", "fit_least_squares", "full_factorial", "ff2n", "definitive_screening", "plackett_burman", "central_composite", "box_behnken", "simplex_lattice", "simplex_centroid", "mixture_vertices", "lhs", "sobol", "space_filling_diagnostics", "fast_flexible_filling", "polynomial_features", "scheffe_features", "mixture_process_features", "effects_coding", "feasible_candidates", "jacobian_features",
           "minimum_aberration", "fractional_factorial", "fractional_factorial_generators", "fold_over", "word_length_pattern", "design_diagnostics",
           "compare_designs", "glm_power", "exact_information", "weighted_information", "d_optimality", "distinct_d_efficiency_bound",
           "a_optimality", "e_optimality", "c_optimality", "g_optimality", "v_optimality", "i_optimality", "evsi", "gaussian_evsi", "fedorov_exchange", "round_and_polish", "score_two_swaps", "k2_exchange", "d_optimal_design", "optimal_design", "next_batch",
           "block_design_diagnostics", "cyclic_block_design", "williams_design", "carryover_counts", "intrablock_analysis", "box_certificate", "ball_certificate", "simplex_certificate", "mnl_information", "maxdiff_information", "choice_error", "continuous_design", "choice_design", "information_batch", "alpha_design", "linear_gaussian_eig", "greedy_eig_design", "nmc_eig", "pce_eig", "posterior_eig_bound", "marginal_eig_bound", "gradient_design", "box_lower_bound", "box_hessian_bounds", "e_optimal_design", "kiefer_certificate", "screen_d", "screen_maximin", "screen_kiefer", "screen_e", "kiefer_design", "kl_robust_design", "policy_eig_bounds", "box_affine_bound", "sensor_placement", "spce_policy_design", "sensor_logdet_bounds", "sensor_gap_bound", "sensor_swap_bounds", "sensor_swap_bounds_batch", "sensor_swap_search", "infonce_eig_bound", "nwj_eig_bound", "box_maximin_design", "d_optimal_layer", "linear_optimal_layer", "linear_newton_finish", "entropic_d_layer", "entropic_linear_layer", "mm_efficiency_certificate", "expdecay_efficiency_certificate", "sampling_time_design", "sensor_round", "infonce_policy_design", "population_fim", "sensor_a_certificate", "power_means", "power_proportions", "cohen_h", "group_sequential_bounds", "group_sequential_power", "group_sequential_inflation", "regret_robust_design", "sensor_a_placement", "box_a_bound", "input_spectrum_design", "input_spectrum_refine", "block_randomization", "stratified_randomization", "select_subset", "wasserstein_nature", "wasserstein_robust_design", "msprt_tau2", "always_valid_test", "population_design", "always_valid_bernoulli", "ancova_power", "cuped_estimate", "dpp_batch", "group_sequential_futility", "always_valid_bernoulli_plan", "always_valid_ttest"]
from .continuous import ball_certificate, box_certificate, continuous_design, simplex_certificate
from .choice import choice_design, choice_error, maxdiff_information, mnl_information
from .bayes import linear_gaussian_eig, greedy_eig_design, nmc_eig, pce_eig, posterior_eig_bound, marginal_eig_bound, gradient_design, policy_eig_bounds, infonce_eig_bound, nwj_eig_bound
from .certificates.robust import expdecay_efficiency_certificate, mm_efficiency_certificate
from .robust import box_a_bound, box_affine_bound, box_hessian_bounds, box_lower_bound, box_maximin_design
from .solvers.kiefer import kiefer_design
from .solvers.kl_robust import kl_robust_design
from .solvers.policy import infonce_policy_design, spce_policy_design
from .solvers.sampling import sampling_time_design
from .solvers.sensor import sensor_a_placement, sensor_gap_bound, sensor_logdet_bounds, sensor_placement, sensor_round, sensor_swap_bounds, sensor_swap_bounds_batch, sensor_swap_search
from .operators.population import population_fim
from .certificates.sensor import sensor_a_certificate
from .power import cohen_h, power_means, power_proportions
from .group_sequential import group_sequential_bounds, group_sequential_futility, group_sequential_inflation, group_sequential_power
from .solvers.regret import regret_robust_design
from .solvers.input_design import input_spectrum_design, input_spectrum_refine
from .randomization import block_randomization, stratified_randomization
from .selection import dpp_batch, evaluation_estimate, evaluation_subset, select_subset
from .solvers.wasserstein import wasserstein_nature, wasserstein_robust_design
from .always_valid import always_valid_bernoulli, always_valid_bernoulli_plan, always_valid_test, always_valid_ttest, msprt_tau2
from .solvers.population_design import population_design
from .cuped import ancova_power, cuped_estimate

from .solvers.differentiable import d_optimal_layer, entropic_d_layer, entropic_linear_layer, linear_optimal_layer
from .solvers.linear_finish import linear_newton_finish
