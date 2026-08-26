"""Independent adversarial verification of targeting and anchoring.

The reference routines in this file are direct translations of the definitions
recorded in NOTES/paper_notes.md and DESIGN.md.  They deliberately do not call
the repository implementation under test.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from povmap.anchor import anchor_logit_shift
from povmap.metrics import (
    area_recall_at,
    arithmetic_ceiling,
    concentration_ceiling,
    pop_recall_at,
)
from povmap.micro_model import anchored_person_masses


def _reference_pop_recall_for_order(actual, pop, order, x):
    """Paper's fractional population-budget knapsack for a fixed order."""
    actual = np.asarray(actual, dtype=np.float64)
    pop = np.asarray(pop, dtype=np.float64)
    remaining = float(x) * math.fsum(pop.tolist())
    reached_poor = 0.0
    for county in order:
        if remaining <= 0.0:
            break
        selected_people = min(float(pop[county]), remaining)
        reached_poor += selected_people * float(actual[county])
        remaining -= selected_people
    all_poor = math.fsum((actual * pop).tolist())
    return reached_poor / all_poor if all_poor > 0.0 else np.nan


def _reference_pop_recall(pred, actual, pop, x):
    """Independent reference for distinct predicted scores."""
    pred = np.asarray(pred, dtype=np.float64)
    if np.unique(pred).size != pred.size:
        raise ValueError("this reference requires distinct predictions")
    order = sorted(range(pred.size), key=pred.__getitem__, reverse=True)
    return _reference_pop_recall_for_order(actual, pop, order, x)


def _orders_consistent_with_descending_ties(scores):
    """Exhaust every ordering allowed by descending-score tie breaking."""
    scores = np.asarray(scores, dtype=np.float64)
    groups = []
    for value in sorted(np.unique(scores).tolist(), reverse=True):
        members = np.flatnonzero(scores == value).tolist()
        groups.append(list(itertools.permutations(members)))
    return [
        tuple(itertools.chain.from_iterable(group_orders))
        for group_orders in itertools.product(*groups)
    ]


def _reference_area_recall_for_orders(pred_order, actual_order, n, x):
    """Paper's equal-cardinality set overlap for two fixed orderings."""
    selected_count = math.floor(float(x) * n + 0.5)
    if selected_count < 1 or selected_count >= n:
        return np.nan
    predicted = set(pred_order[:selected_count])
    truly_poor = set(actual_order[:selected_count])
    return len(predicted & truly_poor) / selected_count


def _assert_200_draw_mean_matches_exhaustive(observed, exhaustive_values):
    """Compare the fixed 200-draw estimate with its exact sampling law.

    Five exact standard errors is a predeclared finite-Monte-Carlo tolerance;
    the exhaustive values supply the population variance rather than an
    estimated one.  This avoids pretending a randomized 200-draw average must
    equal the exhaustive mean bit-for-bit.
    """
    values = np.asarray(exhaustive_values, dtype=np.float64)
    expected = float(values.mean())
    standard_error = float(values.std(ddof=0) / math.sqrt(200))
    if standard_error == 0.0:
        assert observed == pytest.approx(expected, abs=1e-15)
    else:
        assert abs(observed - expected) <= 5.0 * standard_error


def _solve_fixed_population_log_odds_shift(rates, pop, target):
    """Independent bisection for the design's fixed-population anchor."""
    rates = np.asarray(rates, dtype=np.float64)
    weights = np.asarray(pop, dtype=np.float64)
    weights = weights / math.fsum(weights.tolist())

    def shifted_mean(delta):
        odds_factor = math.exp(delta)
        shifted = odds_factor * rates / (1.0 - rates + odds_factor * rates)
        return float(weights @ shifted)

    lower, upper = -80.0, 80.0
    for _ in range(300):
        midpoint = (lower + upper) / 2.0
        if shifted_mean(midpoint) < target:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def test_pop_recall_matches_independent_reference_on_300_seeded_cases():
    rng = np.random.default_rng(20260825)
    for _ in range(300):
        n = int(rng.integers(1, 90))
        # Integer rank plus sub-unit jitter guarantees unique scores.
        pred = rng.permutation(n).astype(np.float64) + rng.uniform(0.0, 0.1, n)
        actual = rng.beta(1.4, 3.2, n)
        pop = np.exp(rng.uniform(math.log(0.01), math.log(1e7), n))
        x = float(rng.uniform(0.005, 0.995))
        expected = _reference_pop_recall(pred, actual, pop, x)
        observed = pop_recall_at(pred, actual, pop, x=x)
        assert observed == pytest.approx(expected, abs=1e-10, rel=0.0)


def test_pop_recall_exact_cumulative_breakpoints_and_n_one():
    pred = np.array([4.0, 3.0, 2.0, 1.0])
    actual = np.array([0.8, 0.3, 0.6, 0.1])
    pop = np.array([10.0, 20.0, 30.0, 40.0])
    total_poor = float(actual @ pop)
    for x, prefix_end in [(0.10, 1), (0.30, 2), (0.60, 3), (1.00, 4)]:
        expected = float(actual[:prefix_end] @ pop[:prefix_end]) / total_poor
        assert pop_recall_at(pred, actual, pop, x=x) == pytest.approx(
            expected, abs=1e-15
        )

    for x in (0.001, 0.30, 0.999):
        assert pop_recall_at([7.0], [0.37], [123.0], x=x) == pytest.approx(x, abs=1e-15)


def test_200_replicate_population_ties_match_exhaustive_small_case():
    # One full county is selected.  The only poor county is first in exactly
    # 3! of the 4! admissible orders, so the exhaustive expectation is 1/4.
    pred = np.zeros(4)
    actual = np.array([1.0, 0.0, 0.0, 0.0])
    pop = np.ones(4)
    orders = _orders_consistent_with_descending_ties(pred)
    exhaustive = [
        _reference_pop_recall_for_order(actual, pop, order, 0.25) for order in orders
    ]
    assert len(orders) == math.factorial(4)
    assert np.mean(exhaustive) == pytest.approx(0.25, abs=1e-15)
    observed = pop_recall_at(pred, actual, pop, x=0.25, n_reps=200, seed=17)
    _assert_200_draw_mean_matches_exhaustive(observed, exhaustive)


def test_200_replicate_area_ties_match_exhaustive_small_case():
    # Both predicted and actual top-one sets are independent uniform draws
    # from four counties.  Exhaust all 4! x 4! pairs rather than assuming it.
    pred = np.zeros(4)
    actual = np.zeros(4)
    pred_orders = _orders_consistent_with_descending_ties(pred)
    actual_orders = _orders_consistent_with_descending_ties(actual)
    exhaustive = [
        _reference_area_recall_for_orders(p_order, a_order, 4, 0.25)
        for p_order in pred_orders
        for a_order in actual_orders
    ]
    assert len(exhaustive) == math.factorial(4) ** 2
    assert np.mean(exhaustive) == pytest.approx(0.25, abs=1e-15)
    observed = area_recall_at(pred, actual, x=0.25, n_reps=200, seed=23)
    _assert_200_draw_mean_matches_exhaustive(observed, exhaustive)


def test_area_recall_uses_half_up_count_and_quantifies_floor_difference():
    # At X=.30 and n=2 or 3, X*n < 1.  Half-up selects one area whereas
    # floor would select none and make recall undefined.
    for n in (2, 3):
        actual = np.arange(n, dtype=np.float64)
        assert area_recall_at(actual, actual, x=0.30) == pytest.approx(1.0)
        assert math.floor(0.30 * n) == 0
        assert math.floor(0.30 * n + 0.5) == 1

    # This rounding choice changes the selected count for exactly half of
    # n=1..254 at X=.30.  It also differs from banker's rounding at n=15.
    n = np.arange(1, 255)
    half_up = np.floor(0.30 * n + 0.5).astype(int)
    floored = np.floor(0.30 * n).astype(int)
    assert np.count_nonzero(half_up != floored) == 127
    assert half_up[14] == 5
    assert round(0.30 * 15) == 4


def test_perfect_population_map_is_geographic_ceiling_on_300_cases():
    rng = np.random.default_rng(7341)
    for _ in range(300):
        n = int(rng.integers(2, 100))
        actual = rng.uniform(1e-7, 1.0, n)
        pop = np.exp(rng.uniform(-5.0, 16.0, n))
        pred = rng.permutation(n).astype(float) + rng.uniform(0.0, 0.1, n)
        x = float(rng.uniform(0.01, 0.95))

        independent_ceiling = _reference_pop_recall(actual, actual, pop, x)
        implemented_ceiling = concentration_ceiling(actual, pop, x=x)
        perfect_recall = pop_recall_at(actual, actual, pop, x=x)
        arbitrary_recall = pop_recall_at(pred, actual, pop, x=x)
        national_rate = float(actual @ pop / pop.sum())
        individual_ceiling = min(1.0, x / national_rate)

        assert perfect_recall == pytest.approx(implemented_ceiling, abs=1e-15)
        assert implemented_ceiling == pytest.approx(
            independent_ceiling, abs=1e-10, rel=0.0
        )
        assert arbitrary_recall <= implemented_ceiling + 1e-9
        assert implemented_ceiling <= individual_ceiling + 1e-9
        assert arithmetic_ceiling(actual, pop, x=x) == pytest.approx(
            individual_ceiling, abs=1e-15
        )


def test_random_equal_population_ranking_has_expected_recall_x():
    # Exhaustion, not a noisy simulation: with equal county populations each
    # county has expected inclusion fraction X under a uniform random order.
    actual = np.array([0.91, 0.72, 0.43, 0.31, 0.19, 0.08, 0.02])
    pop = np.ones(actual.size)
    x = 0.30
    exhaustive = [
        _reference_pop_recall_for_order(actual, pop, order, x)
        for order in itertools.permutations(range(actual.size))
    ]
    assert len(exhaustive) == math.factorial(actual.size)
    assert np.mean(exhaustive) == pytest.approx(x, abs=1e-14)

    observed = pop_recall_at(
        np.zeros(actual.size), actual, pop, x=x, n_reps=200, seed=91
    )
    _assert_200_draw_mean_matches_exhaustive(observed, exhaustive)


def test_unequal_population_tie_sampler_matches_its_exhaustive_expectation():
    # All six random county orders can be exhausted.  A large, poor county is
    # fractionally included less often than X under this county-order design.
    pred = np.zeros(3)
    actual = np.array([1.0, 0.0, 0.0])
    pop = np.array([80.0, 10.0, 10.0])
    x = 0.30
    exhaustive = [
        _reference_pop_recall_for_order(actual, pop, order, x)
        for order in _orders_consistent_with_descending_ties(pred)
    ]
    assert np.mean(exhaustive) == pytest.approx(0.25, abs=1e-15)
    observed = pop_recall_at(pred, actual, pop, x=x, n_reps=200, seed=0)
    _assert_200_draw_mean_matches_exhaustive(observed, exhaustive)
    assert observed == pytest.approx(0.2475, abs=1e-15)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TARGETING-001: random county ordering is not an X lottery when "
        "county populations differ"
    ),
)
def test_random_ranking_expectation_is_x_with_unequal_population():
    pred = np.zeros(3)
    actual = np.array([1.0, 0.0, 0.0])
    pop = np.array([80.0, 10.0, 10.0])
    x = 0.30
    observed = pop_recall_at(pred, actual, pop, x=x, n_reps=200, seed=0)
    # Contract claimed in paper_notes/metrics docstring: random returns X.
    assert observed == pytest.approx(x, abs=1e-15)


def test_anchor_hits_targets_for_extreme_spreads_and_clip_boundaries():
    rng = np.random.default_rng(99173)
    worst_error = 0.0
    for iteration in range(200):
        n = int(rng.integers(2, 180))
        pred = 1.0 / (1.0 + np.exp(-rng.uniform(-14.0, 14.0, n)))
        # ANCHOR-001 fix: no clipping — deep-interior extremes pass through
        # exactly (rank-preserving); exact endpoints are rejected instead.
        if iteration % 4 == 0 and n >= 4:
            pred[:4] = [5e-5, 1e-4, 1.0 - 1e-4, 1.0 - 5e-5]
        pop = np.exp(rng.uniform(-20.0, 20.0, n))
        target = float(rng.uniform(0.02, 0.60))
        anchored = anchor_logit_shift(pred, pop, target)
        achieved = float(anchored @ pop / pop.sum())
        worst_error = max(worst_error, abs(achieved - target))
    assert worst_error <= 1e-8
    for bad in ([0.0, 0.5], [0.5, 1.0]):
        with pytest.raises(ValueError):
            anchor_logit_shift(np.array(bad), np.ones(2), 0.3)


def test_anchor_strictly_preserves_interior_ranks_and_existing_ties():
    pred = np.array([0.0001, 0.0002, 0.02, 0.02, 0.18, 0.51, 0.9998, 0.9999])
    pop = np.array([2.0, 11.0, 7.0, 3.0, 101.0, 5.0, 13.0, 17.0])
    anchored = anchor_logit_shift(pred, pop, target=0.27)
    before_less = pred[:, None] < pred[None, :]
    after_less = anchored[:, None] < anchored[None, :]
    before_equal = pred[:, None] == pred[None, :]
    after_equal = anchored[:, None] == anchored[None, :]
    np.testing.assert_array_equal(after_less, before_less)
    np.testing.assert_array_equal(after_equal, before_equal)


def test_anchor_leaves_both_recall_metrics_invariant_with_existing_ties():
    pred = np.array([0.02, 0.02, 0.11, 0.11, 0.37, 0.70, 0.70, 0.91])
    actual = np.array([0.22, 0.71, 0.09, 0.43, 0.66, 0.31, 0.85, 0.18])
    pop = np.array([11.0, 79.0, 3.0, 41.0, 17.0, 103.0, 5.0, 29.0])
    anchored = anchor_logit_shift(pred, pop, target=0.24)
    for seed in (0, 7, 137):
        assert pop_recall_at(
            anchored, actual, pop, x=0.30, n_reps=200, seed=seed
        ) == pytest.approx(
            pop_recall_at(pred, actual, pop, x=0.30, n_reps=200, seed=seed),
            abs=0.0,
            rel=0.0,
        )
        assert area_recall_at(
            anchored, actual, x=0.30, n_reps=200, seed=seed
        ) == pytest.approx(
            area_recall_at(pred, actual, x=0.30, n_reps=200, seed=seed),
            abs=0.0,
            rel=0.0,
        )


def test_anchor_strict_rank_preservation_deep_into_the_old_clip_zone():
    """ANCHOR-001 fixed: no clipping, so deep-interior values keep every
    strict pairwise relation; exact endpoints are rejected instead."""
    pred = np.array([5e-7, 5e-5, 1e-4, 0.2, 0.8, 1.0 - 1e-4, 1.0 - 5e-5])
    anchored = anchor_logit_shift(pred, np.ones(pred.size), target=0.30)
    np.testing.assert_array_equal(
        anchored[:, None] < anchored[None, :], pred[:, None] < pred[None, :]
    )
    with pytest.raises(ValueError):
        anchor_logit_shift(np.array([0.0, 0.5]), np.ones(2), 0.30)
    with pytest.raises(ValueError):
        anchor_logit_shift(np.array([0.5, 1.0]), np.ones(2), 0.30)


def test_anchor_recall_invariance_across_old_clip_boundary():
    pred = np.array([1e-6, 5e-5])
    actual = np.array([0.0, 1.0])
    pop = np.ones(2)
    anchored = anchor_logit_shift(pred, pop, target=0.20)
    before = np.array([area_recall_at(pred, actual), pop_recall_at(pred, actual, pop)])
    after = np.array(
        [area_recall_at(anchored, actual), pop_recall_at(anchored, actual, pop)]
    )
    np.testing.assert_allclose(after, before, rtol=0.0, atol=0.0)


@pytest.fixture
def mixed_household_mass_case():
    # Households 1, 2, and 4 are mixed-status: 0 < poor persons < universe.
    weights = np.array(
        [
            [0.7, 1.3, 0.2, 2.1, 0.9, 1.7],
            [3.2, 0.4, 1.1, 0.6, 2.5, 0.3],
            [0.1, 4.7, 1.6, 0.8, 0.2, 2.9],
            [1.9, 0.5, 2.3, 1.4, 3.1, 0.7],
        ],
        dtype=np.float64,
    )
    u_cnt = np.array([1.0, 3.0, 4.0, 2.0, 5.0, 1.0])
    p_cnt = np.array([0.0, 1.0, 2.0, 2.0, 3.0, 1.0])
    assert np.any((p_cnt > 0.0) & (p_cnt < u_cnt))
    return weights, p_cnt, u_cnt


def test_anchored_person_masses_is_exact_county_odds_scaling(
    mixed_household_mass_case,
):
    weights, p_cnt, u_cnt = mixed_household_mass_case
    poor0 = np.einsum("ch,h->c", weights, p_cnt)
    nonpoor0 = np.einsum("ch,h->c", weights, u_cnt - p_cnt)
    rate0 = poor0 / (poor0 + nonpoor0)

    universe0 = poor0 + nonpoor0
    for delta in (-5.0, -1.3, 0.0, 0.8, 4.0):
        alpha = math.exp(delta)
        poor, universe = anchored_person_masses(weights, p_cnt, u_cnt, delta)
        expected_rate = alpha * rate0 / (1.0 - rate0 + alpha * rate0)
        # VMICRO-002 fix: universes are held fixed at their pre-anchor
        # values; the poor mass carries the odds-shifted rate exactly.
        np.testing.assert_allclose(universe, universe0, rtol=2e-15, atol=1e-14)
        np.testing.assert_allclose(
            poor, expected_rate * universe0, rtol=2e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            poor / universe, expected_rate, rtol=2e-13, atol=1e-13
        )

    # This case would detect the specifically forbidden shortcut of scaling
    # whole mixed-household weights: it is not a common county logit shift.
    alpha = 3.0
    naively_scaled = weights.copy()
    naively_scaled[:, p_cnt > 0.0] *= alpha
    naive_rate = (naively_scaled @ p_cnt) / (naively_scaled @ u_cnt)
    correct_rate = alpha * rate0 / (1.0 - rate0 + alpha * rate0)
    assert np.max(np.abs(naive_rate - correct_rate)) > 0.02


def test_fixed_population_alpha_matches_shared_logit_anchor_exactly(
    mixed_household_mass_case,
):
    weights, p_cnt, u_cnt = mixed_household_mass_case
    poor0 = weights @ p_cnt
    universe0 = weights @ u_cnt
    rates0 = poor0 / universe0
    fixed_pop = universe0.copy()

    for target in (0.02, 0.15, 0.37, 0.60):
        delta = _solve_fixed_population_log_odds_shift(rates0, fixed_pop, target)
        poor1, universe1 = anchored_person_masses(weights, p_cnt, u_cnt, delta)
        mass_rates = poor1 / universe1
        shared_rates = anchor_logit_shift(rates0, fixed_pop, target)

        np.testing.assert_allclose(mass_rates, shared_rates, rtol=2e-12, atol=2e-13)
        assert float(mass_rates @ fixed_pop / fixed_pop.sum()) == pytest.approx(
            target, abs=2e-13
        )
        log_odds_change = np.log(mass_rates / (1.0 - mass_rates)) - np.log(
            rates0 / (1.0 - rates0)
        )
        np.testing.assert_allclose(log_odds_change, delta, rtol=0.0, atol=2e-13)


def test_fixed_population_micro_anchor_equivalence_on_220_mixed_pool_cases():
    rng = np.random.default_rng(8671)
    for _ in range(220):
        n_household = int(rng.integers(4, 22))
        n_county = int(rng.integers(2, 11))
        u_cnt = rng.integers(2, 8, n_household).astype(float)
        # Every household is mixed-status, which detects whole-household
        # scaling masquerading as poor-person-mass odds scaling.
        p_cnt = np.array(
            [rng.integers(1, int(universe)) for universe in u_cnt], dtype=float
        )
        weights = rng.lognormal(0.0, 1.2, (n_county, n_household))
        poor0 = weights @ p_cnt
        fixed_pop = weights @ u_cnt
        rates0 = poor0 / fixed_pop
        target = float(rng.uniform(0.02, 0.60))

        delta = _solve_fixed_population_log_odds_shift(rates0, fixed_pop, target)
        poor1, universe1 = anchored_person_masses(weights, p_cnt, u_cnt, delta)
        mass_rates = poor1 / universe1
        shared_rates = anchor_logit_shift(rates0, fixed_pop, target)
        np.testing.assert_allclose(mass_rates, shared_rates, rtol=3e-12, atol=3e-13)
        assert np.average(mass_rates, weights=fixed_pop) == pytest.approx(
            target, abs=3e-13
        )
