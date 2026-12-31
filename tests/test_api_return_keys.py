import json
import time
from pathlib import Path
from typing import Callable

import pytest
import torch
import torchoed as t

def rng():
    return torch.Generator().manual_seed(17)


x = torch.linspace(-1, 1, 8, dtype=torch.float64)[:, None]
F = t.polynomial_features(x, 2)
y = x[:, 0].sin() + .1 * torch.randn(8, generator=rng(), dtype=torch.float64)
ids, w = torch.arange(5), torch.full((8,), 1 / 8, dtype=torch.float64)
M, eye = F[ids].T @ F[ids], torch.eye(3, dtype=torch.float64)
fit = t.fit_least_squares(F, y)
groups = (torch.arange(4).repeat_interleave(2),)
ry = y + torch.tensor([0., 0., 2., 2., -2., -2., 1., 1.], dtype=torch.float64)
blocks = t.cyclic_block_design(4, [[0, 1]])
# Initialize torch's lazy transform machinery outside the timed public calls.
torch.func.jacrev(lambda z: z)(x[:1])
with torch.random.fork_rng():
    torch.manual_seed(17)
    model = torch.nn.Linear(1, 1, dtype=torch.float64).eval()
choice, beta = x[:4].reshape(2, 2, 1), torch.zeros(1, dtype=torch.float64)
_vX = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
_vth = torch.randn((1000, 2), generator=rng(), dtype=torch.float64)
_vy = _vth @ _vX.T + torch.randn((1000, 2), generator=rng(), dtype=torch.float64)
_vI = torch.eye(2, dtype=torch.float64)
_v0 = torch.zeros(2, dtype=torch.float64)


class _ConstPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.x = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))

    def forward(self, xh: torch.Tensor, yh: torch.Tensor) -> torch.Tensor:
        return self.x.expand(xh.shape[0], 1)


class _ConstCritic(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.s = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))

    def forward(self, th: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return -self.s * (h[..., :1] - th).pow(2).sum(-1)

CALLS: dict[str, Callable[[], object]] = {
    'maximin_rounding': lambda: t.maximin_rounding(F[None], w, 8, max_iter=10),
    'maximin_design': lambda: t.maximin_design(F[None], max_iter=1, local_max_iter=10),
    'maximin_certificate': lambda: t.maximin_certificate(F[None], w, max_iter=10),
    'efficient_rounding': lambda: t.efficient_rounding(w, 8),
    'approximate_design': lambda: t.approximate_design(F, max_iter=1),
    'residual_bootstrap': lambda: t.residual_bootstrap(F, y, B=2, generator=rng()),
    'fit_least_squares_batched': lambda: t.fit_least_squares_batched(F[None], y[None]),
    'd_max': lambda: t.d_max(y, -1, 1),
    'd_min': lambda: t.d_min(y, -1, 1),
    'd_target': lambda: t.d_target(y, -1, 0, 1),
    'd_overall': lambda: t.d_overall(y.abs(), y.abs()),
    'maximize_desirability': lambda: t.maximize_desirability(lambda z: 1 - z.square().sum(-1), x[0], x[-1]),
    'predict_least_squares': lambda: t.predict_least_squares(fit, F[:2]),
    'prediction_trace': lambda: t.prediction_trace(fit, lambda z: z, F[0], 1, x[:2, 0]),
    'fit_reml': lambda: t.fit_reml(F, ry, groups),
    'predict_reml': lambda: t.predict_reml(t.fit_reml(F, ry, groups), F[:2]),
    'covering_array': lambda: t.covering_array(3, 2),
    'orthogonal_array': lambda: t.orthogonal_array([2, 2]),
    'fit_least_squares': lambda: t.fit_least_squares(F, y),
    'full_factorial': lambda: t.full_factorial([2, 2]),
    'ff2n': lambda: t.ff2n(2),
    'definitive_screening': lambda: t.definitive_screening(3),
    'plackett_burman': lambda: t.plackett_burman(4),
    'central_composite': lambda: t.central_composite(2),
    'box_behnken': lambda: t.box_behnken(3),
    'simplex_lattice': lambda: t.simplex_lattice(3, 2),
    'simplex_centroid': lambda: t.simplex_centroid(3),
    'mixture_vertices': lambda: t.mixture_vertices([0., 0., 0.], [1., 1., 1.]),
    'lhs': lambda: t.lhs(4, 2, generator=rng()),
    'sobol': lambda: t.sobol(4, 2, seed=17),
    'space_filling_diagnostics': lambda: t.space_filling_diagnostics(x),
    'fast_flexible_filling': lambda: t.fast_flexible_filling(3, 1, n_candidates=8, max_iter=1, seed=17),
    'polynomial_features': lambda: t.polynomial_features(x, 2),
    'scheffe_features': lambda: t.scheffe_features(t.simplex_lattice(3, 2)),
    'mixture_process_features': lambda: t.mixture_process_features(t.simplex_lattice(3, 2), x[:6]),
    'effects_coding': lambda: t.effects_coding(torch.tensor([0, 1]), 2),
    'feasible_candidates': lambda: t.feasible_candidates(x),
    'jacobian_features': lambda: t.jacobian_features(model, x),
    'minimum_aberration': lambda: t.minimum_aberration(4, 8),
    'fractional_factorial': lambda: t.fractional_factorial(2, [[0, 1]]),
    'fractional_factorial_generators': lambda: t.fractional_factorial_generators(4, 8),
    'fold_over': lambda: t.fold_over(t.ff2n(2)),
    'word_length_pattern': lambda: t.word_length_pattern(t.ff2n(2)),
    'design_diagnostics': lambda: t.design_diagnostics(F, ids),
    'compare_designs': lambda: t.compare_designs(F, [ids, torch.arange(3, 8)]),
    'glm_power': lambda: t.glm_power(F, torch.zeros(3, dtype=torch.float64), 'poisson', nsim=2, generator=rng()),
    'exact_information': lambda: t.exact_information(F, ids),
    'weighted_information': lambda: t.weighted_information(F, w),
    'd_optimality': lambda: t.d_optimality(M),
    'distinct_d_efficiency_bound': lambda: t.distinct_d_efficiency_bound(F, ids),
    'a_optimality': lambda: t.a_optimality(M),
    'e_optimality': lambda: t.e_optimality(M),
    'c_optimality': lambda: t.c_optimality(M, eye[0]),
    'g_optimality': lambda: t.g_optimality(M, F),
    'v_optimality': lambda: t.v_optimality(M, F),
    'i_optimality': lambda: t.i_optimality(M, eye),
    'fedorov_exchange': lambda: t.fedorov_exchange(F, ids, max_iter=1),
    'round_and_polish': lambda: t.round_and_polish(F, w, 8, max_iter=1),
    'score_two_swaps': lambda: t.score_two_swaps(F, ids),
    'k2_exchange': lambda: t.k2_exchange(F, ids, max_iter=1),
    'd_optimal_design': lambda: t.d_optimal_design(F, 5, restarts=1, max_iter=1, generator=rng()),
    'optimal_design': lambda: t.optimal_design(F, 5, restarts=1, max_iter=1, generator=rng()),
    'next_batch': lambda: t.next_batch(F, ids, 1, restarts=1, max_iter=1, generator=rng()),
    'block_design_diagnostics': lambda: t.block_design_diagnostics(blocks, 4),
    'cyclic_block_design': lambda: t.cyclic_block_design(4, [[0, 1]]),
    'williams_design': lambda: t.williams_design(3),
    'carryover_counts': lambda: t.carryover_counts(t.williams_design(3), 3),
    'intrablock_analysis': lambda: t.intrablock_analysis(y.reshape(4, 2), blocks, 4),
    'box_certificate': lambda: t.box_certificate(x, w),
    'ball_certificate': lambda: t.ball_certificate(x, w),
    'simplex_certificate': lambda: t.simplex_certificate((x + 1) / 2, w),
    'mnl_information': lambda: t.mnl_information(choice, beta),
    'maxdiff_information': lambda: t.maxdiff_information(x[:6].reshape(2, 3, 1), beta),
    'choice_error': lambda: t.choice_error(choice, beta),
    'continuous_design': lambda: t.continuous_design(1, max_iter=1),
    'choice_design': lambda: t.choice_design(x[:4], 2, 2, beta, restarts=1, max_iter=1, generator=rng()),
    'information_batch': lambda: t.information_batch(eye, .1, 1, restarts=1, generator=rng()),
    'alpha_design': lambda: t.alpha_design(6, 3, 2, alpha=torch.tensor([[0, 0], [0, 0], [0, 1]])),
    'linear_gaussian_eig': lambda: t.linear_gaussian_eig(torch.eye(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64)),
    'greedy_eig_design': lambda: t.greedy_eig_design(torch.eye(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64), 2),
    'nmc_eig': lambda: t.nmc_eig(lambda y, th: -(y[:, None, :] - th).pow(2).sum(-1), torch.zeros(2, 1, dtype=torch.float64), torch.zeros(2, 1, dtype=torch.float64), torch.zeros(3, 1, dtype=torch.float64)),
    'pce_eig': lambda: t.pce_eig(lambda y, th: -(y[:, None, :] - th).pow(2).sum(-1), torch.zeros(2, 1, dtype=torch.float64), torch.zeros(2, 1, dtype=torch.float64), torch.zeros(3, 1, dtype=torch.float64)),
    'posterior_eig_bound': lambda: t.posterior_eig_bound(lambda th, yy: torch.distributions.MultivariateNormal(yy @ (_vX.T / 3.0).T, _vI).log_prob(th), torch.distributions.MultivariateNormal(_v0, _vI).log_prob, _vth, _vy),
    'marginal_eig_bound': lambda: t.marginal_eig_bound(lambda yy, th: -0.5 * ((yy[:, None, :] - th @ _vX.T) ** 2).sum(-1), torch.distributions.MultivariateNormal(_v0, 2.0 * _vI).log_prob, _vth, _vy),
    'gradient_design': lambda: t.gradient_design(lambda X: t.linear_gaussian_eig(X, _vI), torch.zeros(2, 2, dtype=torch.float64), steps=2),
    'box_lower_bound': lambda: t.box_lower_bound(torch.tensor([[1.0], [2.0]], dtype=torch.float64), torch.tensor([[[1.0]], [[0.0]]], dtype=torch.float64), torch.zeros(2, dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), torch.tensor([0.1], dtype=torch.float64), b0=1.3862943611198906),
    'e_optimal_design': lambda: t.e_optimal_design(t.polynomial_features(torch.linspace(-1, 1, 5, dtype=torch.float64)[:, None], 2), max_iter=10),
    'kiefer_certificate': lambda: t.kiefer_certificate(F, w, -1.0),
    'screen_d': lambda: t.screen_d(F, w),
    'screen_maximin': lambda: t.screen_maximin(F[None], w),
    'screen_kiefer': lambda: t.screen_kiefer(F, w, -1.0),
    'screen_e': lambda: t.screen_e(F, w, eye / 3.0),
    'box_hessian_bounds': lambda: t.box_hessian_bounds('michaelis_menten', torch.tensor([0.5, 1.0], dtype=torch.float64), torch.tensor([1.0, 0.5], dtype=torch.float64), torch.tensor([2.0, 1.5], dtype=torch.float64)),
    'kiefer_design': lambda: t.kiefer_design(F, -1.0, max_iter=5),
    'kl_robust_design': lambda: t.kl_robust_design(F[None], torch.tensor([1.0], dtype=torch.float64), 0.1, steps=5),
    'policy_eig_bounds': lambda: t.policy_eig_bounds(lambda xh, yh: torch.ones((4, 1), dtype=torch.float64), lambda th, xi, g: th + xi, lambda yy, th, xi: -0.5 * (yy[:, None, :] - th - xi[:, None, :]).square().sum(-1), lambda n, g: torch.randn((n, 1), generator=g, dtype=torch.float64), T=1, L=2, n=4, generator=rng()),
    'box_affine_bound': lambda: t.box_affine_bound(torch.tensor([[1.0], [2.0]], dtype=torch.float64), torch.tensor([[[1.0]], [[0.0]]], dtype=torch.float64), torch.zeros(2, dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), torch.tensor([0.1], dtype=torch.float64), M0=torch.tensor([[2.5]], dtype=torch.float64)),
    'sensor_placement': lambda: t.sensor_placement(torch.eye(3, dtype=torch.float64), 2, max_iter=5),
    'spce_policy_design': lambda: t.spce_policy_design(_ConstPolicy(), lambda th, xi, g: th + xi, lambda yy, th, xi: -0.5 * (yy[:, None, :] - th - xi[:, None, :]).square().sum(-1), lambda n, g: torch.randn((n, 1), generator=g, dtype=torch.float64), T=1, L=2, n=4, steps=1, generator=rng()),
    'sensor_logdet_bounds': lambda: t.sensor_logdet_bounds(torch.eye(3, dtype=torch.float64), torch.full((3,), 2 / 3, dtype=torch.float64), probes=16, lanczos_steps=3, generator=rng()),
    'sensor_gap_bound': lambda: t.sensor_gap_bound(torch.eye(3, dtype=torch.float64), torch.full((3,), 2 / 3, dtype=torch.float64), 2),
    'sensor_swap_bounds': lambda: t.sensor_swap_bounds(torch.eye(3, dtype=torch.float64), torch.tensor([1.0, 0.0, 0.5], dtype=torch.float64), torch.tensor([0]), torch.tensor([1])),
    'sensor_swap_bounds_batch': lambda: t.sensor_swap_bounds_batch(torch.eye(3, dtype=torch.float64), torch.tensor([1.0, 0.0, 0.5], dtype=torch.float64), torch.tensor([[0]]), torch.tensor([[1]])),
    'sensor_swap_search': lambda: t.sensor_swap_search(torch.eye(3, dtype=torch.float64), torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), lambda w, s: (torch.tensor([[0]]), torch.tensor([[1]])), max_steps=1),
    'infonce_eig_bound': lambda: t.infonce_eig_bound(lambda th, yy: -(yy - th).pow(2).sum(-1), torch.zeros(2, 3, 1, dtype=torch.float64), torch.zeros(2, 3, 1, dtype=torch.float64)),
    'nwj_eig_bound': lambda: t.nwj_eig_bound(lambda th, yy: -(yy - th).pow(2).sum(-1), torch.zeros(2, 3, 1, dtype=torch.float64), torch.zeros(2, 3, 1, dtype=torch.float64)),
    'mm_efficiency_certificate': lambda: t.mm_efficiency_certificate(torch.tensor([0.4, 1.0], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), 1.0, 10.0),
    'expdecay_efficiency_certificate': lambda: t.expdecay_efficiency_certificate(torch.tensor([0.0, 0.4], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), 1.0, 5.0),
    'linear_optimal_layer': lambda: t.linear_optimal_layer(torch.eye(2, dtype=torch.float64)),
    'd_optimal_layer': lambda: t.d_optimal_layer(torch.eye(2, dtype=torch.float64)),
    'entropic_d_layer': lambda: t.entropic_d_layer(torch.eye(2, dtype=torch.float64), .1),
    'entropic_linear_layer': lambda: t.entropic_linear_layer(torch.eye(2, dtype=torch.float64), .1),
    'box_maximin_design': lambda: t.box_maximin_design(lambda th: torch.stack([torch.ones(2, dtype=torch.float64), torch.tensor([1.0, 2.0], dtype=torch.float64) * th[0]], dim=1), lambda lo, hi: torch.zeros(2, dtype=torch.float64), torch.tensor([0.8], dtype=torch.float64), torch.tensor([1.2], dtype=torch.float64), eps=0.5, max_boxes=4, max_rounds=2),
    'sampling_time_design': lambda: t.sampling_time_design(lambda ts: torch.stack([torch.exp(-ts), -ts * torch.exp(-ts)], dim=-1), 2.0, n_grid=21, derivative_bounds=(1.0, 1.0, 1.0), tol=1e-6),
    'sensor_round': lambda: t.sensor_round(torch.eye(3, dtype=torch.float64), 2),
    'infonce_policy_design': lambda: t.infonce_policy_design(_ConstPolicy(), _ConstCritic(), lambda th, xi, g: th + xi, lambda n, g: torch.randn((n, 1), generator=g, dtype=torch.float64), T=1, K=2, n=2, steps=1, generator=rng()),
    'population_fim': lambda: t.population_fim(lambda ts, beta, b: (beta[0] + b[0]) * torch.exp(-(beta[1] + b[1]) * ts), torch.tensor([0.5, 1.0], dtype=torch.float64), torch.tensor([1.0, 0.5], dtype=torch.float64), torch.tensor([0.1, 0.1], dtype=torch.float64), sigma_add2=0.01),
    'sensor_a_certificate': lambda: t.sensor_a_certificate(torch.eye(3, dtype=torch.float64), torch.full((3,), 2 / 3, dtype=torch.float64), 2, gamma_half=lambda v: v, gamma_norm_bound=1.0, probes=8, generator=rng()),
    'power_means': lambda: t.power_means(0.5, n=16),
    'power_proportions': lambda: t.power_proportions(0.5, n=32.0),
    'cohen_h': lambda: t.cohen_h(0.6, 0.4),
    'group_sequential_bounds': lambda: t.group_sequential_bounds(torch.tensor([0.5, 1.0], dtype=torch.float64), n_nodes=32),
    'group_sequential_power': lambda: t.group_sequential_power(torch.tensor([2.5, 2.0], dtype=torch.float64), torch.tensor([0.5, 1.0], dtype=torch.float64), 2.5, n_nodes=32),
    'group_sequential_inflation': lambda: t.group_sequential_inflation(torch.tensor([2.5, 2.0], dtype=torch.float64), torch.tensor([0.5, 1.0], dtype=torch.float64), n_nodes=32),
    'regret_robust_design': lambda: t.regret_robust_design([F, F], steps=5),
    'sensor_a_placement': lambda: t.sensor_a_placement(torch.eye(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64), 3.0, 2, max_iter=10),
    'box_a_bound': lambda: t.box_a_bound(torch.eye(2, dtype=torch.float64), torch.zeros((2, 2, 1), dtype=torch.float64), torch.zeros(2, dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), torch.tensor([0.1], dtype=torch.float64), reference_weights=torch.tensor([0.5, 0.5], dtype=torch.float64)),
    'input_spectrum_design': lambda: t.input_spectrum_design(torch.tensor([1.0], dtype=torch.float64), torch.tensor([-0.5], dtype=torch.float64), n_grid=8, max_iter=10),
    'input_spectrum_refine': lambda: t.input_spectrum_refine(torch.tensor([1.0], dtype=torch.float64), torch.tensor([-0.5], dtype=torch.float64)),
    'block_randomization': lambda: t.block_randomization(8, generator=torch.Generator().manual_seed(0)),
    'stratified_randomization': lambda: t.stratified_randomization(torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]), generator=torch.Generator().manual_seed(0)),
    'select_subset': lambda: t.select_subset(torch.eye(4, 2, dtype=torch.float64) + 0.1, 2, relax_iter=10),
    'wasserstein_nature': lambda: t.wasserstein_nature(torch.tensor([1.0, 2.0], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64), 0.2),
    'wasserstein_robust_design': lambda: t.wasserstein_robust_design(torch.stack([torch.eye(2, dtype=torch.float64), 2.0 * torch.eye(2, dtype=torch.float64)]), torch.tensor([0.0, 0.0], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64), 0.1, iters=10),
    'msprt_tau2': lambda: t.msprt_tau2(1.0, 100),
    'always_valid_test': lambda: t.always_valid_test(torch.zeros(4, dtype=torch.float64), v=1.0, horizon=100),
    'population_design': lambda: t.population_design(lambda tt, b, eta: (b[0] + eta[0]) * torch.exp(-(b[1] + eta[1]) * tt), torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64), 2, torch.tensor([1.0, 0.5], dtype=torch.float64), torch.tensor([0.1, 0.1], dtype=torch.float64), sigma_add2=0.01, max_iter=10),
    'always_valid_bernoulli': lambda: t.always_valid_bernoulli(torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64), torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)),
    'ancova_power': lambda: t.ancova_power(0.5, n=20, k=1, r2=0.25, nodes=32),
    'cuped_estimate': lambda: t.cuped_estimate(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float64), torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float64), torch.tensor([[0.1], [0.4], [0.2], [0.3], [0.6], [0.5]], dtype=torch.float64)),
    'evaluation_subset': lambda: t.evaluation_subset(torch.ones(4, 1, dtype=torch.float64), 2, generator=rng()),
    'evaluation_estimate': lambda: t.evaluation_estimate(
        torch.ones(4, 1, dtype=torch.float64), torch.ones(2, dtype=torch.float64),
        t.evaluation_subset(torch.ones(4, 1, dtype=torch.float64), 2, generator=rng()),
        torch.zeros(1, dtype=torch.float64)),
    'dpp_batch': lambda: t.dpp_batch(torch.eye(4, 2, dtype=torch.float64) + 0.1, 2, generator=rng()),
    'group_sequential_futility': lambda: t.group_sequential_futility(torch.tensor([0.5, 1.0], dtype=torch.float64), n_nodes=32),
    'always_valid_bernoulli_plan': lambda: t.always_valid_bernoulli_plan(0.6, 0.5, n=20),
    'always_valid_ttest': lambda: t.always_valid_ttest(torch.tensor([0.1, -0.3, 0.7, 0.2], dtype=torch.float64), g=1.0),
    'evsi': lambda: t.evsi(torch.tensor([0.6, 0.4], dtype=torch.float64), torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64), torch.eye(2, dtype=torch.float64)),
    'gaussian_evsi': lambda: t.gaussian_evsi(torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.zeros(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64), 1.0, torch.tensor([0.0, 0.1], dtype=torch.float64), torch.eye(2, dtype=torch.float64)),
    'linear_newton_finish': lambda: t.linear_newton_finish(F, max_iter=50, newton_steps=5),
}

def kind(obj):
    if isinstance(obj, dict):
        return {'type': 'dict', 'keys': sorted(list(obj) + [f'{k}.{s}' for k, v in obj.items() if isinstance(v, dict) for s in v])}
    if isinstance(obj, torch.Tensor):
        return {'type': 'tensor'}
    if isinstance(obj, tuple):
        return {'type': 'tuple[' + ','.join(kind(v)['type'] for v in obj) + ']'}
    return {'type': type(obj).__name__}

def snapshot():
    result, times = {}, {}
    for name, call in CALLS.items():
        start = time.perf_counter()
        result[name] = kind(call())
        times[name] = time.perf_counter() - start
    return result, times

@pytest.fixture(scope='module')
def current():
    return snapshot()

def test_completeness():
    assert set(CALLS) == set(t.__all__)

def test_no_removal(current):
    for name, frozen in json.loads(Path(__file__).with_name('api_return_keys.json').read_text(encoding='utf-8')).items():
        actual = current[0][name]
        assert frozen['type'] == actual['type']
        if frozen['type'] == 'dict':
            assert set(frozen['keys']) <= set(actual['keys'])

def test_snapshot_is_current(current, capsys):
    with capsys.disabled():
        print('API return calls seconds:', sum(current[1].values()), 'calls >0.2s:', {k: v for k, v in current[1].items() if v > .2})
    assert current[0] == json.loads(Path(__file__).with_name('api_return_keys.json').read_text(encoding='utf-8'))

if __name__ == '__main__':
    result, times = snapshot()
    print('seconds:', sum(times.values()), 'calls >0.2s:', {k: v for k, v in times.items() if v > .2})
    Path(__file__).with_name('api_return_keys.json').write_text(json.dumps(result, sort_keys=True, indent=1) + '\n', encoding='utf-8')
