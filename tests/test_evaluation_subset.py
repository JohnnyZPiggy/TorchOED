"""Exact small-population enumeration checks for evaluation-set sampling."""
import itertools

import pytest
import torch

from torchoed import evaluation_estimate, evaluation_subset


def _population():
    x = torch.linspace(-1, 1, 6, dtype=torch.float64)
    X = torch.stack((torch.ones_like(x), x), dim=1)
    y = X.new_tensor([.1, .5, .4, .9, .7, 1.2])
    return X, y, X.new_tensor([19 / 30, 33 / 70])


def _enumerate_cp(target, n):
    sets = torch.tensor(list(itertools.combinations(range(target.numel()), n)))
    indicators = target.new_zeros((sets.shape[0], target.numel()))
    indicators.scatter_(1, sets, 1)
    reduced = indicators[:, :-1]
    theta = target.new_zeros(target.numel() - 1)
    for _ in range(30):
        prob = (reduced @ theta).softmax(0)
        mean = prob @ reduced
        mismatch = mean - target[:-1]
        if float(mismatch.abs().max()) < 1e-14:
            return sets, prob, indicators.mT @ (prob[:, None] * indicators)
        centered = reduced - mean
        theta -= torch.linalg.solve(centered.mT @ (prob[:, None] * centered), mismatch)
    raise AssertionError("enumerated CP fit stalled")


def _estimate_moments(X, y, coef, target, sets, probabilities, pairs):
    estimates, variances = [], []
    for draws in sets:
        sample = {"indices": draws, "inclusion": target, "pair_inclusion": pairs[draws[:, None], draws]}
        result = evaluation_estimate(X, y[draws], sample, coef)
        estimates.append(result["estimate"])
        variances.append(result["variance"])
    values = torch.stack(estimates)
    mean = probabilities @ values
    return mean, probabilities @ (values - mean).square(), probabilities @ torch.stack(variances)


def test_section_238_srs_oracle():
    X, y, coef = _population()
    result = evaluation_subset(X, 3)
    assert torch.equal(result["inclusion"], X.new_full((6,), .5))
    sets = torch.tensor(list(itertools.combinations(range(6), 3)))
    pairs = X.new_full((6, 6), .2)
    pairs.diagonal().fill_(.5)
    mean, variance, variance_est = _estimate_moments(X, y, coef, result["inclusion"], sets, X.new_full((20,), .05), pairs)
    assert float(mean) == pytest.approx(float(y.mean()), rel=0, abs=1e-14)
    assert float(variance) == pytest.approx(172 / 39375, rel=0, abs=1e-14)
    assert float(variance_est) == pytest.approx(172 / 39375, rel=0, abs=1e-14)


def test_section_238_weighted_oracle():
    X, y, coef = _population()
    weights = X.new_tensor([.5, 0, 0, 0, 0, .5])
    with pytest.raises(ValueError, match="non-certainty"):
        evaluation_subset(X, 3, weights=weights, mix=.5)
    target = X.new_tensor([.75, .375, .375, .375, .375, .75])
    sampled = evaluation_subset(X, 3, weights=weights, mix=.75)
    torch.testing.assert_close(sampled["inclusion"], target, rtol=0, atol=1e-12)
    sets, probabilities, pairs = _enumerate_cp(target, 3)
    draws = sampled["indices"]
    torch.testing.assert_close(sampled["pair_inclusion"], pairs[draws[:, None], draws], rtol=0, atol=1e-12)
    _, variance, variance_est = _estimate_moments(X, y, coef, target, sets, probabilities, pairs)
    assert float(variance) == pytest.approx(6.7930932051e-3, rel=0, abs=1e-9)
    assert float(variance_est) == pytest.approx(float(variance), rel=0, abs=1e-9)


def test_conditional_poisson_pair_and_frequencies():
    gen = torch.Generator().manual_seed(238)
    X = torch.zeros(7, 2, dtype=torch.float64)
    weights = torch.rand(7, dtype=X.dtype, generator=gen)
    weights /= weights.sum()
    target = 3 * (.5 * weights + .5 / 7)
    assert bool((target < 1).all())
    _, _, expected = _enumerate_cp(target, 3)
    counts = torch.zeros(7, dtype=torch.int64)
    draws = 2_000
    for draw in range(draws):
        sample = evaluation_subset(X, 3, weights=weights, mix=.5, generator=gen)
        indices = sample["indices"]
        if draw == 0:
            torch.testing.assert_close(sample["pair_inclusion"], expected[indices[:, None], indices], rtol=0, atol=1e-12)
        counts[indices] += 1
    standard_error = (target * (1 - target) / draws).sqrt()
    deviation = (counts.to(target) / draws - target).abs() / standard_error
    print(float(deviation.max()))
    assert bool((deviation <= 5).all())


def test_section_239_scale_oracle():
    X, y, coef = _population()
    numerator = X.new_tensor([65, 157, 146, 181, 227, 100])
    target = numerator / 292
    sample = evaluation_subset(X, 3, scale=numerator / 1050, mix=0)
    torch.testing.assert_close(sample["inclusion"], target, rtol=0, atol=1e-12)
    sets, probabilities, pairs = _enumerate_cp(target, 3)
    _, variance, variance_est = _estimate_moments(X, y, coef, target, sets, probabilities, pairs)
    assert float(variance) == pytest.approx(3.3264196521e-3, rel=0, abs=1e-9)
    assert float(variance_est) == pytest.approx(float(variance), rel=0, abs=1e-9)
    assert variance < 172 / 39375


def test_scale_allocation_anticipated_variance():
    generator = torch.Generator().manual_seed(239)
    X = torch.zeros(9, 2, dtype=torch.float64)
    scale = torch.rand(9, dtype=X.dtype, generator=generator) + .25
    scale[0], scale[-1] = 0., 10.
    sample = evaluation_subset(X, 4, scale=scale, mix=.2, generator=generator)
    pi = sample["inclusion"]
    assert float(pi.sum()) == pytest.approx(4, abs=1e-12, rel=0)
    optimal = (pi - .2 * 4 / 9) / .8
    uncapped = (optimal < 1 - 1e-12) & (scale > 0)
    capped = optimal >= 1 - 1e-12
    assert bool(capped.any())
    c = optimal[uncapped][0] / scale[uncapped][0]
    torch.testing.assert_close(optimal[uncapped], c * scale[uncapped], rtol=0, atol=1e-12)
    assert bool((c * scale[capped] >= 1).all())
    assert float(((1 / pi - 1) * scale.square()).sum()) <= float((9 / 4 - 1) * scale.square().sum())
