"""Independent adversarial checks for the paper's core fold metrics.

The reference routines in this file are direct translations of the metric
definitions in NOTES/paper_notes.md.  They intentionally do not reuse any
implementation helpers from :mod:`povmap.metrics`.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest

from povmap.metrics import (
    area_gini,
    dispersion_ratio,
    mse_decomposition,
    spearman_full,
    spearman_tail40,
)

RANDOM_CASES = 300


def _ref_error_decomposition(pred, actual):
    """Paper definition, accumulated independently with ``math.fsum``."""
    errors = [float(p) - float(a) for p, a in zip(pred, actual, strict=True)]
    n = len(errors)
    if n == 0:
        return {key: math.nan for key in ("mse", "level", "pattern", "bias", "mae")}
    bias = math.fsum(errors) / n
    mse = math.fsum(error * error for error in errors) / n
    pattern = math.fsum((error - bias) ** 2 for error in errors) / n
    return {
        "mse": mse,
        "level": bias * bias,
        "pattern": pattern,
        "bias": bias,
        "mae": math.fsum(abs(error) for error in errors) / n,
    }


def _average_ranks(values):
    """Assign one-based midranks without scipy's rank implementation."""
    values = [float(value) for value in values]
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        midrank = ((start + 1) + stop) / 2.0
        for position in range(start, stop):
            ranks[order[position]] = midrank
        start = stop
    return ranks


def _ref_spearman(pred, actual):
    """Pearson correlation of independently constructed midranks."""
    if len(pred) != len(actual):
        raise ValueError("aligned fold arrays must have equal lengths")
    if len(pred) < 2:
        return math.nan
    pred_rank = _average_ranks(pred)
    actual_rank = _average_ranks(actual)
    pred_mean = math.fsum(pred_rank) / len(pred_rank)
    actual_mean = math.fsum(actual_rank) / len(actual_rank)
    pred_delta = [rank - pred_mean for rank in pred_rank]
    actual_delta = [rank - actual_mean for rank in actual_rank]
    pred_ss = math.fsum(delta * delta for delta in pred_delta)
    actual_ss = math.fsum(delta * delta for delta in actual_delta)
    if pred_ss == 0.0 or actual_ss == 0.0:
        return math.nan
    covariance = math.fsum(
        left * right for left, right in zip(pred_delta, actual_delta, strict=True)
    )
    return covariance / math.sqrt(pred_ss * actual_ss)


def _ref_tail40(pred, actual, share=0.40):
    """Select the highest actual rates, then correlate within that subset."""
    count = math.floor(share * len(actual))
    if count < 3:
        return math.nan
    # Input order is the only deterministic convention available when actual
    # rates tie exactly at the cutoff; the paper itself leaves that tie open.
    poorest = sorted(range(len(actual)), key=lambda i: (-actual[i], i))[:count]
    return _ref_spearman([pred[i] for i in poorest], [actual[i] for i in poorest])


def _ref_sample_sd(values):
    values = [float(value) for value in values]
    if len(values) < 2:
        return math.nan
    mean = math.fsum(values) / len(values)
    return math.sqrt(
        math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    )


def _ref_dispersion_ratio(pred, actual):
    numerator = _ref_sample_sd(pred)
    denominator = _ref_sample_sd(actual)
    if denominator == 0.0:
        if numerator == 0.0:
            return math.nan
        return math.inf
    return numerator / denominator


def _ref_gini_mean_absolute_difference(rates):
    """G = sum_ij |x_i-x_j| / (2 n^2 mean(x)), per the requested identity."""
    values = [float(rate) for rate in rates]
    n = len(values)
    if n == 0:
        return math.nan
    mean = math.fsum(values) / n
    if mean <= 0.0:
        return math.nan
    pairwise_distance = math.fsum(
        abs(left - right) for left in values for right in values
    )
    return pairwise_distance / (2.0 * n * n * mean)


def _assert_same_float(observed, expected, *, atol=5e-15, rtol=5e-14):
    if math.isnan(expected):
        assert math.isnan(observed)
    elif math.isinf(expected):
        assert observed == expected
    else:
        assert observed == pytest.approx(expected, abs=atol, rel=rtol)


def test_mse_mae_and_decomposition_match_300_seeded_reference_cases():
    rng = np.random.default_rng(0x5EED)
    for case in range(RANDOM_CASES):
        n = int(rng.integers(1, 300))
        actual = rng.beta(1.2, 3.5, n)
        pred = np.clip(actual + rng.normal(0.0, 0.25, n), 0.0, 1.0)
        if case % 37 == 0:
            pred = actual.copy()
        elif case % 41 == 0:
            pred = actual + 0.125

        observed = mse_decomposition(pred, actual)
        expected = _ref_error_decomposition(pred, actual)
        for key in ("mse", "level", "pattern", "bias", "mae"):
            _assert_same_float(observed[key], expected[key])

        # This is the paper's defining identity, checked separately from the
        # independently accumulated reference values above.
        assert observed["mse"] == pytest.approx(
            observed["level"] + observed["pattern"], abs=5e-16, rel=5e-14
        )


@pytest.mark.parametrize(
    ("pred", "actual", "expected"),
    [
        ([0.7], [0.2], {"mse": 0.25, "level": 0.25, "pattern": 0.0, "mae": 0.5}),
        (
            [0.1, 0.9],
            [0.1, 0.9],
            {"mse": 0.0, "level": 0.0, "pattern": 0.0, "mae": 0.0},
        ),
        (
            [0.0, 1.0],
            [1.0, 0.0],
            {"mse": 1.0, "level": 0.0, "pattern": 1.0, "mae": 1.0},
        ),
    ],
)
def test_mse_decomposition_adversarial_small_and_exact_cases(pred, actual, expected):
    observed = mse_decomposition(pred, actual)
    for key, value in expected.items():
        assert observed[key] == pytest.approx(value, abs=1e-15)
    if expected["mse"] == 0.0:
        assert math.isnan(observed["level_share"])


def test_full_and_tail_spearman_match_300_seeded_midrank_reference_cases():
    rng = np.random.default_rng(0x7A1140)
    for case in range(RANDOM_CASES):
        n = int(rng.integers(13, 255))
        # Discrete grids deliberately create both ordinary rank ties and ties
        # at the tail selection boundary.
        actual = rng.integers(0, 13, n).astype(float)
        pred = rng.integers(0, 17, n).astype(float)
        actual[0], actual[1] = 0.0, 12.0  # keep the full vector nonconstant
        if case % 19 == 0:
            pred.fill(4.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            observed_full = spearman_full(pred, actual)
            observed_tail = spearman_tail40(pred, actual)
        _assert_same_float(observed_full, _ref_spearman(pred, actual), atol=2e-14)
        # The stable-order reference applies only when no actual-rate tie
        # straddles the tail boundary; tied boundaries use the randomized
        # averaging convention, tested separately below.
        k = math.floor(0.40 * n)
        order = np.argsort(-actual, kind="stable")
        boundary_tied = actual[order[k - 1]] == actual[order[k]]
        if not boundary_tied:
            _assert_same_float(observed_tail, _ref_tail40(pred, actual), atol=2e-14)


def test_tail40_is_selected_by_actual_poverty_not_prediction():
    actual = np.linspace(0.05, 0.50, 20)
    pred = actual.copy()
    pred[-8:] = pred[-8:][::-1]
    assert _ref_tail40(pred, actual) == pytest.approx(-1.0)
    assert spearman_tail40(pred, actual) == pytest.approx(-1.0)
    assert spearman_full(pred, actual) > 0.5


def test_tail40_floor_rounding_materiality_for_every_n_13_through_254():
    changed_deltas = []
    for n in range(13, 255):
        floor_count = math.floor(0.40 * n)
        half_up_count = math.floor(0.40 * n + 0.5)
        actual = np.arange(n, dtype=float)
        pred = actual.copy()
        if half_up_count > floor_count:
            # The extra county admitted by rounding is predicted above every
            # truly poorer county. Floor excludes it and therefore scores 1.
            pred[n - half_up_count] = n + 1.0

        observed = spearman_tail40(pred, actual)
        expected_floor = _ref_tail40(pred, actual)
        assert observed == pytest.approx(expected_floor, abs=2e-14)

        if half_up_count > floor_count:
            poorest_half_up = sorted(range(n), key=lambda i: (-actual[i], i))[
                :half_up_count
            ]
            expected_half_up = _ref_spearman(
                pred[poorest_half_up], actual[poorest_half_up]
            )
            changed_deltas.append(expected_floor - expected_half_up)

    # Half-up and floor select different counts for 97 sizes in this range;
    # the constructed Spearman effect is still > .05 even at the largest n.
    assert len(changed_deltas) == 97
    assert min(changed_deltas) > 0.05
    assert max(changed_deltas) > 0.80


def test_spearman_constant_and_tiny_subsets_return_nan():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert math.isnan(spearman_full(np.ones(20), np.arange(20)))
        assert math.isnan(spearman_full(np.arange(20), np.ones(20)))
        assert math.isnan(spearman_tail40(np.ones(20), np.arange(20)))
        assert math.isnan(spearman_tail40(np.arange(20), np.ones(20)))
    # floor(.4 * 7) = 2: the implementation intentionally declines to report
    # a correlation for such a degenerate tail.
    assert math.isnan(spearman_tail40(np.arange(7), np.arange(7)))
    assert math.isnan(spearman_full([0.2], [0.7]))


def test_mc001_full_spearman_two_nonconstant_areas():
    actual = [0.2, 0.8]
    pred = [0.1, 0.9]
    expected = _ref_spearman(pred, actual)
    assert expected == pytest.approx(1.0)
    assert spearman_full(pred, actual) == pytest.approx(expected)


def test_tail40_boundary_tie_uses_randomized_averaging():
    """Ties at the tail boundary average over randomized orderings (the
    recall metrics' convention), so the statistic is input-order robust —
    the fix for this file's original open question."""
    actual = np.array([0, 1, 2, 3, 4, 5, 5, 5, 6, 7], dtype=float)
    pred = np.array([0, 1, 2, 3, 4, 100, -100, 50, 6, 7], dtype=float)
    observed = spearman_tail40(pred, actual)
    # Same seed -> exactly reproducible.
    assert observed == spearman_tail40(pred, actual)
    # Enumerate the stable-order value under every ordering of the tied
    # trio: the randomized average must sit strictly inside that envelope.
    tied = [5, 6, 7]
    vals = []
    for perm in itertools.permutations(tied):
        order = [0, 1, 2, 3, 4, *perm, 8, 9]
        vals.append(_ref_tail40(pred[order], actual[order]))
    assert min(vals) < max(vals)  # the tie genuinely matters here
    assert min(vals) - 1e-12 <= observed <= max(vals) + 1e-12
    # A row permutation of the tied group no longer swings the result the
    # way stable-order selection did (Monte-Carlo tolerance, 200 reps).
    permutation = np.array([0, 1, 2, 3, 4, 7, 5, 6, 8, 9])
    permuted = spearman_tail40(pred[permutation], actual[permutation])
    assert observed == pytest.approx(permuted, abs=0.12)


def test_dispersion_ratio_matches_300_seeded_sample_sd_reference_cases():
    rng = np.random.default_rng(0xDD0F)
    for case in range(RANDOM_CASES):
        n = int(rng.integers(2, 300))
        actual = rng.uniform(0.0, 1.0, n)
        pred = rng.uniform(0.0, 1.0, n)
        if case % 29 == 0:
            pred = 0.2 + 0.65 * actual
        expected = _ref_dispersion_ratio(pred, actual)
        observed = dispersion_ratio(pred, actual)
        _assert_same_float(observed, expected, atol=2e-14)


def test_dispersion_ddof_is_material_to_each_sd_but_cancels_from_ratio():
    for n in range(2, 50):
        actual = np.linspace(0.02, 0.91, n) ** 2
        pred = np.linspace(0.81, 0.04, n) ** 3
        actual_sample = np.std(actual, ddof=1)
        actual_population = np.std(actual, ddof=0)
        pred_sample = np.std(pred, ddof=1)
        pred_population = np.std(pred, ddof=0)

        assert actual_sample / actual_population == pytest.approx(
            math.sqrt(n / (n - 1)), rel=2e-14
        )
        assert pred_sample / pred_population == pytest.approx(
            math.sqrt(n / (n - 1)), rel=2e-14
        )
        assert pred_sample / actual_sample == pytest.approx(
            pred_population / actual_population, rel=2e-14
        )
        assert dispersion_ratio(pred, actual) == pytest.approx(
            pred_sample / actual_sample, rel=2e-14
        )


def test_dispersion_degenerate_actual_sd_has_mathematical_nan_or_infinity():
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        assert dispersion_ratio([0.2, 0.2, 0.2], [0.1, 0.4, 0.8]) == pytest.approx(
            0.0, abs=1e-15
        )
        assert math.isnan(dispersion_ratio([0.2], [0.4]))
        assert math.isnan(dispersion_ratio([0.2, 0.2], [0.4, 0.4]))
        assert math.isinf(dispersion_ratio([0.1, 0.9], [0.4, 0.4]))


def test_area_gini_matches_300_seeded_mean_absolute_difference_cases():
    rng = np.random.default_rng(0x61A1)
    for case in range(RANDOM_CASES):
        n = int(rng.integers(1, 80))
        rates = rng.beta(0.7, 2.5, n)
        rates[rng.random(n) < 0.15] = 0.0
        if case % 31 == 0:
            rates.fill(float(rng.uniform(1e-6, 0.9)))
        observed = area_gini(rates)
        expected = _ref_gini_mean_absolute_difference(rates)
        _assert_same_float(observed, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("n", [2, 3, 10, 101])
def test_area_gini_one_nonzero_matches_mean_absolute_formula(n):
    rates = np.zeros(n)
    rates[-1] = 0.73
    expected = _ref_gini_mean_absolute_difference(rates)
    assert expected == pytest.approx((n - 1) / n, abs=1e-15)
    assert area_gini(rates) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize(
    "rates",
    [
        np.array([0.3, 0.3]),
        np.full(37, 0.3),
        np.array([0.0, 1.0]),
        np.array([0.1, 0.3]),
        np.array([0.42]),
    ],
)
def test_area_gini_adversarial_equal_n2_and_singleton_edges(rates):
    assert area_gini(rates) == pytest.approx(
        _ref_gini_mean_absolute_difference(rates), abs=1e-10
    )


def test_area_gini_zero_mean_and_empty_inputs_are_undefined():
    assert math.isnan(area_gini([]))
    assert math.isnan(area_gini(np.zeros(20)))
