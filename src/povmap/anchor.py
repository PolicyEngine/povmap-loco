"""Level anchoring: the paper's single monotone logit shift (Section 2.4).

Solve delta so the population-weighted mean of F(F^-1(pred) + delta) equals
the external target headcount. Strictly monotone, so every ranking-based
metric is invariant — the anchor supplies the level and only the level.

Input contract (ANCHOR-001 fix): predictions must be STRICTLY inside
(0, 1) — every estimator in this repo guarantees that (beta/micro rates are
interior by construction; RF predictions are convex combinations of
interior rates). No clipping is applied: a hard clip would collapse
distinct sub-clip predictions into ties and silently change rankings.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit


def anchor_logit_shift(pred, pop, target: float):
    """Return anchored predictions; pop-weighted mean equals `target`."""
    pred = np.asarray(pred, float)
    if not np.all((pred > 0.0) & (pred < 1.0)):
        raise ValueError(
            "predictions must be strictly inside (0, 1); the anchor never "
            "clips (ANCHOR-001)"
        )
    z = logit(pred)
    w = np.asarray(pop, float)
    w = w / w.sum()
    if not 0 < target < 1:
        raise ValueError(f"target headcount must be in (0,1), got {target}")

    def gap(delta):
        return float(w @ expit(z + delta)) - target

    delta = brentq(gap, -40.0, 40.0)
    return expit(z + delta)
