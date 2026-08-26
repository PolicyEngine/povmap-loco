import numpy as np
import pytest
from scipy.stats import spearmanr

from povmap.anchor import anchor_logit_shift
from povmap.metrics import (
    area_gini,
    area_recall_at,
    arithmetic_ceiling,
    attainment,
    concentration_ceiling,
    dispersion_ratio,
    mse_decomposition,
    pop_recall_at,
    spearman_full,
    spearman_tail40,
)

RNG = np.random.default_rng(42)


def test_mse_decomposition_adds_up():
    pred = RNG.uniform(0, 1, 200)
    actual = RNG.uniform(0, 1, 200)
    d = mse_decomposition(pred, actual)
    assert d["mse"] == pytest.approx(d["level"] + d["pattern"], rel=1e-12)
    shifted = mse_decomposition(pred + 0.1, pred)
    assert shifted["level"] == pytest.approx(0.01, rel=1e-9)
    assert shifted["pattern"] == pytest.approx(0.0, abs=1e-12)


def test_spearman_tail40_targets_poorest_by_actual():
    actual = np.linspace(0.05, 0.5, 20)
    pred = actual.copy()
    pred[-8:] = pred[-8:][::-1]  # invert ordering among the 8 poorest
    assert spearman_full(pred, actual) > 0.5
    assert spearman_tail40(pred, actual) == pytest.approx(-1.0)


def test_dispersion_and_gini():
    actual = np.array([0.1, 0.2, 0.3, 0.4])
    assert dispersion_ratio(actual * 0.5 + 0.1, actual) == pytest.approx(0.5)
    assert area_gini(np.full(10, 0.3)) == pytest.approx(0.0, abs=1e-12)
    n = 10
    x = np.zeros(n)
    x[-1] = 1.0
    assert area_gini(x) == pytest.approx((n - 1) / n)


def test_pop_recall_hand_case():
    # Areas: pop 100 each, rates .5 .4 .1 .0; X=0.30 -> budget 120 people.
    # Perfect: area1 (50 poor) + 0.2*area2 (8 poor) = 58 of 100 poor -> .58
    actual = np.array([0.5, 0.4, 0.1, 0.0])
    pop = np.array([100.0, 100, 100, 100])
    assert concentration_ceiling(actual, pop, x=0.30) == pytest.approx(0.58)
    # Ranking area3 first, then area2: 10 poor + 0.2 * 40 poor -> 18/100 = .18
    pred = np.array([0.1, 0.2, 0.9, 0.0])
    assert pop_recall_at(pred, actual, pop, x=0.30) == pytest.approx(
        (10 + 0.2 * 40) / 100
    )
    assert arithmetic_ceiling(actual, pop, x=0.30) == pytest.approx(
        min(1, 0.30 / 0.25)
    )


def test_pop_recall_random_close_to_x():
    n = 400
    actual = RNG.uniform(0, 0.5, n)
    pop = RNG.uniform(10, 1000, n)
    vals = [
        pop_recall_at(RNG.permutation(n).astype(float), actual, pop, x=0.30)
        for _ in range(50)
    ]
    assert np.mean(vals) == pytest.approx(0.30, abs=0.02)


def test_area_recall_perfect_and_random():
    actual = RNG.uniform(0, 1, 100)
    assert area_recall_at(actual, actual, x=0.30) == pytest.approx(1.0)
    r = area_recall_at(np.arange(100, dtype=float), RNG.permutation(100).astype(float))
    assert 0.0 <= r <= 1.0


def test_attainment_ladder():
    assert attainment(0.415, 0.30, 0.470) == pytest.approx(0.6765, abs=1e-3)


def test_anchor_hits_target_and_preserves_ranks():
    pred = RNG.uniform(0.02, 0.6, 300)
    pop = RNG.uniform(50, 5000, 300)
    target = 0.19
    anchored = anchor_logit_shift(pred, pop, target)
    assert float((pop / pop.sum()) @ anchored) == pytest.approx(target, abs=1e-8)
    assert spearmanr(pred, anchored).statistic == pytest.approx(1.0)
    d = mse_decomposition(anchored, np.full(300, target))
    assert abs(d["bias"]) < 0.05  # pop-weighted anchored, unweighted bias small
