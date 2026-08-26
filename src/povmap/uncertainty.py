"""Conformal intervals (paper Section 2.5) and the benchmark-noise ceiling.

Conformal machinery mirrors the paper exactly as recorded in
NOTES/paper_notes.md: for held-out fold h the calibration set pools the
absolute LOCO residuals of ALL OTHER folds (residuals computed AFTER
anchoring — the caller passes anchored residuals), the 90% half-width is the
k-th order statistic with k = min(n, ceil((n+1)(1-alpha))), and per-area
intervals are clipped to [0, 1] (weakly conservative).

The benchmark-noise ceiling is NOT a paper mechanism — it is the US bonus
specified in DESIGN.md ("Benchmark noise floor"): convert 90% MOEs to
sigma = MOE/1.645, simulate pairs of independent noisy draws of the
benchmark, and report the expected metric between the two draws — the
ceiling ANY method could attain against a benchmark this noisy.

No file I/O here; every function takes aligned arrays.
"""

import math
from fractions import Fraction

import numpy as np

from povmap.metrics import (
    attainment,
    concentration_ceiling,
    pop_recall_at,
    spearman_full,
    spearman_tail40,
)


def conformal_halfwidth(abs_residuals, alpha: float = 0.10) -> float:
    """Split-conformal half-width q (paper Section 2.5).

    q is the k-th order statistic (1-indexed, ascending) of the pooled
    absolute residuals, with k = min(n, ceil((n+1)*(1-alpha))) — the paper's
    finite-sample-corrected empirical quantile, weakly conservative under
    exchangeability.

    Implementation note (float robustness, not a mechanism change): alpha is
    converted to an exact rational via Fraction(...).limit_denominator(10**6)
    so that ceil((n+1)*(1-alpha)) is evaluated in exact arithmetic —
    binary-float noise (e.g. 20 * 0.9 = 18.000000000000004) would otherwise
    push k up by one whenever the product is an exact integer.
    """
    r = np.asarray(abs_residuals, float).ravel()
    n = r.size
    if n == 0:
        raise ValueError("abs_residuals is empty; conformal half-width undefined")
    if not np.all(np.isfinite(r)) or np.any(r < 0):
        raise ValueError("abs_residuals must be finite and non-negative")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    alpha_exact = Fraction(float(alpha)).limit_denominator(10**6)
    k = min(n, math.ceil((n + 1) * (1 - alpha_exact)))
    return float(np.sort(r)[k - 1])


def loco_conformal_halfwidths(
    per_fold_abs_residuals: dict, alpha: float = 0.10
) -> dict:
    """Per-fold LOCO-conformal half-widths (paper Section 2.5).

    For each fold h, the calibration set pools the absolute residual arrays
    of ALL OTHER folds — the paper pools the other 12 countries' LOCO
    residuals, computed after anchoring. The CALLER passes anchored absolute
    residuals; this function only pools and takes order statistics. Returns
    {fold: half-width} in the input's key order.
    """
    folds = list(per_fold_abs_residuals)
    if len(folds) < 2:
        raise ValueError("need at least 2 folds to pool leave-one-out residuals")
    arrays = {h: np.asarray(per_fold_abs_residuals[h], float).ravel() for h in folds}
    return {
        h: conformal_halfwidth(
            np.concatenate([arrays[g] for g in folds if g != h]), alpha=alpha
        )
        for h in folds
    }


def interval_coverage_width(pred, actual, q: float) -> dict:
    """Empirical coverage and mean width of intervals [pred - q, pred + q].

    Mirrors the paper's Section 2.5 interval per area:
    [max(0, pred - q), min(1, pred + q)], clipped to [0, 1]. Coverage is the
    share of actual values inside their interval (bounds inclusive) — the
    quantity the paper reports as empirical coverage (panel mean 0.892).
    mean_width is the mean of the clipped widths.
    """
    pred = np.asarray(pred, float)
    actual = np.asarray(actual, float)
    if not np.isfinite(q) or q < 0:
        raise ValueError(f"half-width q must be finite and >= 0, got {q}")
    lo = np.clip(pred - q, 0.0, 1.0)
    hi = np.clip(pred + q, 0.0, 1.0)
    covered = (actual >= lo) & (actual <= hi)
    return {
        "coverage": float(covered.mean()),
        "mean_width": float((hi - lo).mean()),
    }


def _mean_defined(values) -> float:
    """Mean over defined (non-NaN) replicate values; NaN if none defined.

    Metric functions return NaN where a replicate's statistic is undefined
    (e.g. tail-40 with fewer than 3 tail areas, attainment when a draw's
    concentration ceiling does not exceed X). DESIGN.md does not specify
    handling; undefined replicates are excluded from the mean, and an
    all-undefined metric reports NaN. Documented implementation choice.
    """
    v = np.asarray(values, float)
    defined = v[~np.isnan(v)]
    return float(defined.mean()) if defined.size else float("nan")


def benchmark_noise_ceiling(
    rate,
    moe90,
    pop,
    x: float = 0.30,
    n_reps: int = 200,
    seed: int = 0,
) -> dict:
    """Metric ceiling implied by benchmark sampling noise (DESIGN.md bonus).

    NOT a paper mechanism — this is the US "benchmark noise floor" exercise
    specified in DESIGN.md: sigma = moe90 / 1.645 (Census 90% MOE to SE), and
    per replicate TWO independent noisy versions of the benchmark are drawn,
    b1, b2 ~ N(rate, sigma^2), clipped to [0, 1]. With b1 in the actual role
    and b2 in the predicted role, compute spearman_full, spearman_tail40,
    pop_recall_at(b2, b1, pop, x), and that recall's attainment against
    concentration_ceiling(b1, pop, x); symmetrize by also swapping the roles
    of b1 and b2. Returns the replicate means:
    {full_spearman, tail40_spearman, pop_recall, attainment}.

    This is the expected score of one noisy draw of the truth evaluated
    against another — the ceiling ANY method could reach against a benchmark
    this noisy. All metric functions are imported from povmap.metrics (never
    reimplemented). Noise is drawn as sigma * z with shared standard-normal
    z across calls at the same seed, so ceilings at different MOE levels use
    common random numbers. Deterministic given seed.

    rate, pop: 1-D arrays over areas. moe90: scalar or per-area array of 90%
    margins of error on the same rate scale.
    """
    rate = np.asarray(rate, float).ravel()
    pop = np.asarray(pop, float).ravel()
    sigma = np.asarray(moe90, float) / 1.645
    n = rate.size
    if pop.size != n:
        raise ValueError("rate and pop must have the same length")
    if sigma.ndim > 0 and sigma.size not in (1, n):
        raise ValueError("moe90 must be scalar or match rate's length")
    if np.any(sigma < 0):
        raise ValueError("moe90 must be non-negative")
    if n_reps < 1:
        raise ValueError("n_reps must be >= 1")
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal((n_reps, n))
    z2 = rng.standard_normal((n_reps, n))
    fulls, tails, recalls, attains = [], [], [], []
    for i in range(n_reps):
        b1 = np.clip(rate + sigma * z1[i], 0.0, 1.0)
        b2 = np.clip(rate + sigma * z2[i], 0.0, 1.0)
        for pred_b, actual_b in ((b2, b1), (b1, b2)):
            fulls.append(spearman_full(pred_b, actual_b))
            tails.append(spearman_tail40(pred_b, actual_b))
            recall = pop_recall_at(pred_b, actual_b, pop, x=x)
            recalls.append(recall)
            ceiling = concentration_ceiling(actual_b, pop, x=x)
            attains.append(attainment(recall, x, ceiling))
    return {
        "full_spearman": _mean_defined(fulls),
        "tail40_spearman": _mean_defined(tails),
        "pop_recall": _mean_defined(recalls),
        "attainment": _mean_defined(attains),
    }
