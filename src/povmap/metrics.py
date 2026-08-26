"""Evaluation metrics implementing Section 2.6 of the benchmark paper exactly.

Definitions recorded in NOTES/paper_notes.md. Every function scores ONE fold
(one held-out state's counties); inputs are aligned 1-D arrays.
"""

import numpy as np
from scipy.stats import spearmanr


def mse_decomposition(pred, actual) -> dict:
    """MSE = bias^2 (level) + centred MSE (pattern); also MAE and bias."""
    pred = np.asarray(pred, float)
    actual = np.asarray(actual, float)
    err = pred - actual
    bias = err.mean()
    mse = (err**2).mean()
    level = bias**2
    pattern = ((err - bias) ** 2).mean()
    return {
        "mse": mse,
        "level": level,
        "pattern": pattern,
        "bias": bias,
        "mae": np.abs(err).mean(),
        "level_share": level / mse if mse > 0 else np.nan,
    }


def spearman_full(pred, actual) -> float:
    # n=2 is defined (+/-1); constant vectors return NaN naturally (MC-001).
    if len(np.asarray(pred)) < 2:
        return np.nan
    return float(spearmanr(pred, actual).statistic)


def spearman_tail40(
    pred, actual, tail_share: float = 0.40, n_reps: int = 200, seed: int = 0
) -> float:
    """Spearman within the poorest `tail_share` of areas by ACTUAL rate.

    Subset size k = floor(tail_share * n); NaN when k < 3 (undefined). The
    paper does not state its rounding; floor is used here and the choice is
    sensitivity-checked in tests.

    Ties in actual at the k-boundary (common: SAIPE publishes rates at one
    decimal) are resolved by averaging over `n_reps` randomized tie-break
    orderings — the same convention the recall metrics use — because the
    boundary composition can swing the statistic materially (verification
    open question, tests/verify/METRICS_...FINDINGS.md).
    """
    pred = np.asarray(pred, float)
    actual = np.asarray(actual, float)
    n = len(actual)
    k = int(np.floor(tail_share * n))
    if k < 3:
        return np.nan
    order = np.argsort(-actual, kind="stable")
    # Randomization only matters when the k-boundary splits a tie group.
    boundary_tied = n > k and actual[order[k - 1]] == actual[order[k]]
    rng = np.random.default_rng(seed)
    reps = n_reps if boundary_tied else 1
    vals = []
    for _ in range(reps):
        idx = np.lexsort((rng.random(n), -actual))[:k]  # poorest = highest
        r = spearmanr(pred[idx], actual[idx]).statistic
        if np.isfinite(r):
            vals.append(float(r))
    return float(np.mean(vals)) if vals else np.nan


def dispersion_ratio(pred, actual) -> float:
    """Predicted / actual within-fold standard deviation (sample SD)."""
    return float(np.std(pred, ddof=1) / np.std(actual, ddof=1))


def area_gini(rates) -> float:
    """Unweighted Gini of poverty rates across areas (paper Figure A4)."""
    x = np.sort(np.asarray(rates, float))
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return np.nan
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def area_recall_at(pred, actual, x: float = 0.30, n_reps: int = 200, seed: int = 0):
    """Area-counted recall at budget X (paper metric 4).

    Select m = round(x*n) areas by predicted rate (descending); recall = share
    of the m truly-poorest (by actual) captured. Precision = recall by
    construction. Ties broken by averaging `n_reps` randomized replicates
    (paper: 200), applied to both the predicted and actual orderings.
    """
    pred = np.asarray(pred, float)
    actual = np.asarray(actual, float)
    n = len(pred)
    m = int(np.floor(x * n + 0.5))
    if m < 1 or m >= n:
        return np.nan
    rng = np.random.default_rng(seed)
    has_ties = len(np.unique(pred)) < n or len(np.unique(actual)) < n
    reps = n_reps if has_ties else 1
    vals = []
    for _ in range(reps):
        top_pred = set(np.lexsort((rng.random(n), -pred))[:m])
        top_act = set(np.lexsort((rng.random(n), -actual))[:m])
        vals.append(len(top_pred & top_act) / m)
    return float(np.mean(vals))


def pop_recall_at(
    pred, actual, pop, x: float = 0.30, n_reps: int = 200, seed: int = 0
):
    """Population-weighted recall at budget X (paper metric 5).

    Order areas by predicted rate (descending), accumulate population until
    share x of the total is covered — the marginal area enters FRACTIONALLY so
    the budget lands exactly on x — and return the share of the poor (by
    actual: pop_c * actual_c) living in the selected mass. Ranking by actual
    returns the concentration ceiling C(x). Ties in pred are averaged over
    randomized whole-county orderings.

    Reference-line note (TARGETING-001): the ladder's "no targeting" value X
    is the INDIVIDUAL lottery, taken analytically — never from this function.
    A randomized ranking of whole counties does not have expectation exactly
    X when populations are lumpy, so fully-tied predictions score the
    county-ordering law, not the individual lottery.
    """
    pred = np.asarray(pred, float)
    actual = np.asarray(actual, float)
    pop = np.asarray(pop, float)
    n = len(pred)
    budget = x * pop.sum()
    poor = actual * pop
    total_poor = poor.sum()
    if total_poor <= 0 or n == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    reps = n_reps if len(np.unique(pred)) < n else 1
    vals = []
    for _ in range(reps):
        order = np.lexsort((rng.random(n), -pred))
        p_sorted = pop[order]
        poor_sorted = poor[order]
        cum = np.cumsum(p_sorted)
        j = int(np.searchsorted(cum, budget))
        if j >= n:
            vals.append(1.0)
            continue
        covered = poor_sorted[:j].sum()
        prev = cum[j - 1] if j > 0 else 0.0
        covered += (budget - prev) / p_sorted[j] * poor_sorted[j]
        vals.append(covered / total_poor)
    return float(np.mean(vals))


def concentration_ceiling(actual, pop, x: float = 0.30) -> float:
    """C(X): what a perfect map reaches — rank by actual itself."""
    return pop_recall_at(actual, actual, pop, x=x)


def arithmetic_ceiling(actual, pop, x: float = 0.30) -> float:
    """min(1, X/p): perfect targeting of individuals, p = pop-weighted rate."""
    pop = np.asarray(pop, float)
    p = float((np.asarray(actual, float) * pop).sum() / pop.sum())
    return min(1.0, x / p) if p > 0 else np.nan


def attainment(recall: float, x: float, ceiling: float) -> float:
    """Share of the achievable gain over a lottery: (recall - X)/(C(X) - X)."""
    if not np.isfinite(recall) or not np.isfinite(ceiling) or ceiling <= x:
        return np.nan
    return (recall - x) / (ceiling - x)
