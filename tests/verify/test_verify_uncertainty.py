"""Adversarial verification of uncertainty quantities against independent refs.

The reference helpers below are derived from NOTES/paper_notes.md and
DESIGN.md.  They intentionally do not call the corresponding production
helpers in ``povmap.uncertainty``.
"""

import itertools
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

from povmap.uncertainty import (
    _mean_defined,
    benchmark_noise_ceiling,
    conformal_halfwidth,
    interval_coverage_width,
    loco_conformal_halfwidths,
)

ALPHAS = (Fraction(1, 20), Fraction(1, 10), Fraction(1, 4))


def _reference_conformal_halfwidth(residuals, alpha: Fraction) -> float:
    """Paper order statistic, with the ceiling evaluated as integers."""
    ordered = sorted(float(value) for value in residuals)
    n = len(ordered)
    if not n:
        raise ValueError("empty calibration sample")
    numerator = (n + 1) * (alpha.denominator - alpha.numerator)
    k_uncapped = (numerator + alpha.denominator - 1) // alpha.denominator
    k = min(n, k_uncapped)
    return ordered[k - 1]


def _reference_loco_halfwidths(folds, alpha: Fraction):
    return {
        held_out: _reference_conformal_halfwidth(
            [
                residual
                for fold, values in folds.items()
                if fold != held_out
                for residual in values
            ],
            alpha,
        )
        for held_out in folds
    }


def _average_ranks(values):
    """One-based average ranks for ties, implemented without scipy."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = ((start + 1) + stop) / 2
        start = stop
    return ranks


def _reference_spearman(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.size < 3:
        return float("nan")
    left_rank = _average_ranks(left)
    right_rank = _average_ranks(right)
    left_centred = left_rank - left_rank.mean()
    right_centred = right_rank - right_rank.mean()
    denominator = np.sqrt(
        np.dot(left_centred, left_centred) * np.dot(right_centred, right_centred)
    )
    if denominator == 0:
        return float("nan")
    return float(np.dot(left_centred, right_centred) / denominator)


def _reference_tail40_spearman(pred, actual):
    actual = np.asarray(actual, dtype=float)
    k = math.floor(0.4 * actual.size)
    if k < 3:
        return float("nan")
    poorest = np.argsort(-actual, kind="stable")[:k]
    return _reference_spearman(np.asarray(pred)[poorest], actual[poorest])


def _reference_noise_rank_ceilings(rate, moe90, n_reps, seed):
    """Independent-draw rank ceilings from DESIGN.md, symmetrized."""
    rate = np.asarray(rate, dtype=float)
    sigma = np.broadcast_to(np.asarray(moe90, dtype=float) / 1.645, rate.shape)
    rng = np.random.default_rng(seed)
    # One tensor makes the two independently generated streams explicit.
    standard_normals = rng.standard_normal((2, n_reps, rate.size))
    draws = np.clip(
        rate[None, None, :] + sigma[None, None, :] * standard_normals,
        0.0,
        1.0,
    )
    full = []
    tail = []
    for rep in range(n_reps):
        first, second = draws[:, rep, :]
        full.extend(
            (
                _reference_spearman(second, first),
                _reference_spearman(first, second),
            )
        )
        tail.extend(
            (
                _reference_tail40_spearman(second, first),
                _reference_tail40_spearman(first, second),
            )
        )
    return float(np.nanmean(full)), float(np.nanmean(tail))


def test_conformal_order_statistic_exact_fraction_exhaustive_n_1_to_500():
    """All 1,500 required n/alpha pairs agree, including integer products."""
    rng = np.random.default_rng(20260825)
    for alpha in ALPHAS:
        for n in range(1, 501):
            residuals = rng.uniform(0.0, 1.0, size=n)
            expected = _reference_conformal_halfwidth(residuals, alpha)
            observed = conformal_halfwidth(residuals, alpha=float(alpha))
            assert observed == expected, (n, alpha)

    # (19 + 1) * (1 - 1/10) is exactly 18, so the 18th—not 19th—is used.
    residuals = np.arange(1.0, 20.0)
    assert conformal_halfwidth(residuals, alpha=0.10) == 18.0


def test_loco_pool_excludes_own_fold_on_250_seeded_panels():
    rng = np.random.default_rng(31051991)
    for case in range(250):
        n_folds = int(rng.integers(2, 14))
        folds = {
            f"fold-{fold}": rng.uniform(0.0, 0.5, size=int(rng.integers(1, 25)))
            for fold in range(n_folds)
        }
        alpha = ALPHAS[case % len(ALPHAS)]
        assert loco_conformal_halfwidths(
            folds, alpha=float(alpha)
        ) == _reference_loco_halfwidths(folds, alpha)

    # Sentinels make leakage of the held-out fold directly observable.
    sentinels = {"a": [1000.0], "b": [0.1], "c": [0.2]}
    assert loco_conformal_halfwidths(sentinels, alpha=0.25)["a"] == 0.2


def test_clipped_interval_coverage_is_absolute_residual_rule_300_cases():
    """For p,y in [0,1], clipping cannot change membership.

    Since y >= 0 and y <= 1, y >= max(0,p-q) iff y >= p-q, and
    y <= min(1,p+q) iff y <= p+q.  Thus coverage is exactly |p-y| <= q.
    """
    rng = np.random.default_rng(11072026)
    for _ in range(300):
        size = int(rng.integers(1, 80))
        pred = rng.uniform(0.0, 1.0, size=size)
        actual = rng.uniform(0.0, 1.0, size=size)
        q = float(rng.uniform(0.0, 1.2))
        observed = interval_coverage_width(pred, actual, q)
        expected_covered = np.abs(pred - actual) <= q
        expected_width = np.minimum(1.0, pred + q) - np.maximum(0.0, pred - q)
        assert observed["coverage"] == pytest.approx(expected_covered.mean())
        assert observed["mean_width"] == pytest.approx(expected_width.mean())

    # Inclusive endpoints and both clip boundaries.
    pred = np.array([0.0, 0.02, 0.5, 0.98, 1.0])
    q = 0.1
    actual = np.array([0.1, 0.12, 0.4, 0.88, 0.9])
    assert interval_coverage_width(pred, actual, q)["coverage"] == 1.0


def test_loco_exchangeable_12_fold_simulation_has_nominal_coverage():
    rng = np.random.default_rng(20260825)
    n_folds, per_fold = 12, 250
    predictions = {}
    actuals = {}
    residuals = {}
    for fold in range(n_folds):
        actual = np.full(per_fold, 0.5)
        error = rng.normal(0.0, 0.05, size=per_fold)
        pred = actual + error
        assert np.all((0 <= pred) & (pred <= 1))
        predictions[fold] = pred
        actuals[fold] = actual
        residuals[fold] = np.abs(error)

    halfwidths = loco_conformal_halfwidths(residuals, alpha=0.10)
    coverage = np.mean(
        [
            interval_coverage_width(predictions[fold], actuals[fold], halfwidths[fold])[
                "coverage"
            ]
            for fold in range(n_folds)
        ]
    )
    assert 0.85 <= coverage <= 0.95


def test_noise_ceiling_matches_independent_draw_reference_211_replicates():
    rate = np.linspace(0.2, 0.8, 53)
    pop = np.geomspace(100.0, 20_000.0, rate.size)
    n_reps = 211
    seed = 44017
    expected_full, expected_tail = _reference_noise_rank_ceilings(
        rate, 0.12, n_reps, seed
    )
    observed = benchmark_noise_ceiling(rate, 0.12, pop, n_reps=n_reps, seed=seed)
    assert observed["full_spearman"] == pytest.approx(expected_full, abs=1e-14)
    assert observed["tail40_spearman"] == pytest.approx(expected_tail, abs=1e-14)

    # Reusing one draw in both roles would make each value exactly one.
    assert observed["full_spearman"] < 0.99
    assert observed["tail40_spearman"] < 0.99


def test_noise_rank_ceilings_converge_to_one_and_tail_falls_with_moe():
    rate = np.linspace(0.3, 0.7, 120)
    pop = np.linspace(100.0, 3_000.0, rate.size)

    noiseless = benchmark_noise_ceiling(rate, 0.0, pop, n_reps=7, seed=9)
    vanishing = benchmark_noise_ceiling(rate, 1e-12, pop, n_reps=7, seed=9)
    for output in (noiseless, vanishing):
        assert output["full_spearman"] == pytest.approx(1.0, abs=1e-14)
        assert output["tail40_spearman"] == pytest.approx(1.0, abs=1e-14)

    tails = [
        benchmark_noise_ceiling(rate, moe, pop, n_reps=211, seed=8675309)[
            "tail40_spearman"
        ]
        for moe in (0.005, 0.02, 0.06, 0.12)
    ]
    assert all(later < earlier for earlier, later in itertools.pairwise(tails))


def test_noise_ceiling_nan_aggregation_matches_documented_policy():
    assert _mean_defined([np.nan, 0.2, np.nan, 0.6]) == pytest.approx(0.4)
    assert np.isnan(_mean_defined([np.nan, np.nan]))

    # With a constant noiseless benchmark, every rank replicate and every
    # attainment replicate is undefined.  Defined population recall remains.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        observed = benchmark_noise_ceiling(
            np.full(20, 0.4),
            0.0,
            np.ones(20),
            n_reps=3,
            seed=1,
        )
    assert np.isnan(observed["full_spearman"])
    assert np.isnan(observed["tail40_spearman"])
    assert observed["pop_recall"] == pytest.approx(0.30)
    assert np.isnan(observed["attainment"])
