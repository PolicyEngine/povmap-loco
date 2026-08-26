import numpy as np
import pytest

from povmap.uncertainty import (
    benchmark_noise_ceiling,
    conformal_halfwidth,
    interval_coverage_width,
    loco_conformal_halfwidths,
)

RNG = np.random.default_rng(7)


def test_conformal_halfwidth_hand_cases():
    # n=100, alpha=0.10: k = min(100, ceil(101*0.9)) = 91 -> 91st smallest.
    residuals = np.arange(1, 101, dtype=float)
    assert conformal_halfwidth(residuals, alpha=0.10) == 91.0
    # Order must not matter (function sorts ascending).
    assert conformal_halfwidth(residuals[::-1], alpha=0.10) == 91.0
    # n=5, alpha=0.5: k = ceil(6*0.5) = 3 -> third smallest.
    assert conformal_halfwidth([5.0, 1.0, 4.0, 2.0, 3.0], alpha=0.5) == 3.0


def test_conformal_halfwidth_caps_k_at_n_and_exact_integer_products():
    # n=3, alpha=0.10: ceil(4*0.9) = 4 -> capped at n -> the maximum.
    assert conformal_halfwidth([0.2, 0.5, 0.1], alpha=0.10) == 0.5
    # n=19, alpha=0.10: (n+1)*(1-alpha) = 18 exactly; naive float ceil gives
    # 19 (20*0.9 = 18.000000000000004). Exact-rational k must be 18.
    residuals = np.arange(1, 20, dtype=float)
    assert conformal_halfwidth(residuals, alpha=0.10) == 18.0


def test_conformal_halfwidth_input_validation():
    with pytest.raises(ValueError):
        conformal_halfwidth([], alpha=0.10)
    with pytest.raises(ValueError):
        conformal_halfwidth([0.1, -0.2])
    with pytest.raises(ValueError):
        conformal_halfwidth([0.1, np.nan])
    with pytest.raises(ValueError):
        conformal_halfwidth([0.1, 0.2], alpha=0.0)


def test_loco_halfwidths_exclude_own_fold():
    folds = {"a": np.array([0.1]), "b": np.array([0.2]), "c": np.array([0.3])}
    qs = loco_conformal_halfwidths(folds, alpha=0.5)
    # Each pool has n=2, k = min(2, ceil(3*0.5)) = 2 -> max of the OTHER two.
    assert qs == {"a": 0.3, "b": 0.3, "c": 0.2}
    assert list(qs) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        loco_conformal_halfwidths({"only": np.array([0.1])})


def test_loco_conformal_coverage_exchangeable_folds():
    # Residuals iid across 12 folds -> empirical coverage of the LOCO
    # intervals should sit near the nominal 90% (weakly conservative).
    rng = np.random.default_rng(11)
    n_folds, n_areas = 12, 80
    preds, actuals, abs_res = {}, {}, {}
    for h in range(n_folds):
        actual = rng.uniform(0.2, 0.5, n_areas)
        err = rng.normal(0.0, 0.05, n_areas)
        pred = actual + err  # stays inside (0, 1) for these ranges
        preds[h], actuals[h] = pred, actual
        abs_res[h] = np.abs(err)
    qs = loco_conformal_halfwidths(abs_res, alpha=0.10)
    covs = [
        interval_coverage_width(preds[h], actuals[h], qs[h])["coverage"]
        for h in range(n_folds)
    ]
    assert 0.86 <= float(np.mean(covs)) <= 0.94
    # Half-widths should approximate the 90th pct of |N(0, 0.05)| ~ 0.0822.
    assert all(0.06 < q < 0.11 for q in qs.values())


def test_interval_clipping_and_coverage_logic():
    # pred=0.02, q=0.1 -> [max(0, -0.08), 0.12] = [0, 0.12] -> width 0.12.
    out = interval_coverage_width(np.array([0.02]), np.array([0.5]), 0.1)
    assert out["mean_width"] == pytest.approx(0.12)
    assert out["coverage"] == 0.0
    # Upper clip: pred=0.95, q=0.1 -> [0.85, 1.0] -> width 0.15.
    out_hi = interval_coverage_width(np.array([0.95]), np.array([0.99]), 0.1)
    assert out_hi["mean_width"] == pytest.approx(0.15)
    assert out_hi["coverage"] == 1.0
    # Exact coverage: intervals [0, 0.12], [0.4, 0.6], [0.8, 1.0].
    pred = np.array([0.02, 0.5, 0.9])
    actual = np.array([0.11, 0.65, 0.79])
    out3 = interval_coverage_width(pred, actual, 0.1)
    assert out3["coverage"] == pytest.approx(1 / 3)
    assert out3["mean_width"] == pytest.approx((0.12 + 0.2 + 0.2) / 3)
    # Bounds are inclusive: actual exactly at pred + q counts as covered.
    at_bound = interval_coverage_width(np.array([0.5]), np.array([0.6]), 0.1)
    assert at_bound["coverage"] == 1.0
    with pytest.raises(ValueError):
        interval_coverage_width(pred, actual, -0.1)


@pytest.fixture(scope="module")
def county_synthetic():
    rate = RNG.uniform(0.05, 0.40, 200)
    pop = RNG.uniform(500, 50_000, 200)
    return rate, pop


def test_noise_ceiling_zero_moe_is_perfect(county_synthetic):
    rate, pop = county_synthetic
    out = benchmark_noise_ceiling(rate, 0.0, pop, n_reps=8, seed=3)
    # sigma=0 -> b1 == b2 == rate exactly: a noiseless benchmark is fully
    # recoverable, so every ceiling is 1 (pop_recall hits C(0.30) itself).
    assert out["full_spearman"] == pytest.approx(1.0, abs=1e-12)
    assert out["tail40_spearman"] == pytest.approx(1.0, abs=1e-12)
    assert out["attainment"] == pytest.approx(1.0, abs=1e-9)
    assert 0.30 < out["pop_recall"] < 1.0


def test_noise_ceiling_degrades_with_moe(county_synthetic):
    rate, pop = county_synthetic
    small = benchmark_noise_ceiling(rate, 0.02, pop, n_reps=200, seed=0)
    large = benchmark_noise_ceiling(rate, 0.10, pop, n_reps=200, seed=0)
    # Same seed -> common random numbers: more noise strictly lowers ranks.
    assert large["tail40_spearman"] < small["tail40_spearman"]
    assert large["full_spearman"] < small["full_spearman"]
    assert large["pop_recall"] < small["pop_recall"]
    assert large["attainment"] < small["attainment"]
    # Noisy benchmarks cap all metrics strictly below perfect.
    assert 0.0 < large["tail40_spearman"] < 1.0
    assert 0.0 < large["attainment"] < 1.0


def test_noise_ceiling_deterministic_and_takes_moe_array(county_synthetic):
    rate, pop = county_synthetic
    moe = RNG.uniform(0.03, 0.12, 200)  # per-county MOEs like real ACS
    a = benchmark_noise_ceiling(rate, moe, pop, n_reps=50, seed=42)
    b = benchmark_noise_ceiling(rate, moe, pop, n_reps=50, seed=42)
    assert a == b
    assert set(a) == {"full_spearman", "tail40_spearman", "pop_recall", "attainment"}
    assert all(np.isfinite(v) for v in a.values())
    c = benchmark_noise_ceiling(rate, moe, pop, n_reps=50, seed=43)
    assert c != a  # different seed, different draws
    assert c["full_spearman"] == pytest.approx(a["full_spearman"], abs=0.05)


def test_noise_ceiling_input_validation(county_synthetic):
    rate, pop = county_synthetic
    with pytest.raises(ValueError):
        benchmark_noise_ceiling(rate, 0.05, pop[:-1])
    with pytest.raises(ValueError):
        benchmark_noise_ceiling(rate, np.full(7, 0.05), pop)
    with pytest.raises(ValueError):
        benchmark_noise_ceiling(rate, -0.05, pop)
    with pytest.raises(ValueError):
        benchmark_noise_ceiling(rate, 0.05, pop, n_reps=0)
