"""Assemble the county feature matrix; per-fold preprocessing discipline."""

import numpy as np
import pandas as pd

from povmap.paths import PROCESSED, load_counties


def load_feature_matrix() -> pd.DataFrame:
    """Merge every data/processed/features_*.parquet on geoid.

    Returns geoid, state_fips + all candidate feature columns.
    """
    df = load_counties(with_geometry=False)[["geoid", "state_fips"]].copy()
    parts = sorted(PROCESSED.glob("features_*.parquet"))
    if not parts:
        raise FileNotFoundError("no features_*.parquet built yet")
    for p in parts:
        f = pd.read_parquet(p)
        if "geoid" not in f.columns:
            raise ValueError(f"{p} lacks geoid")
        df = df.merge(f, on="geoid", how="left", validate="1:1")
    return df


def correlation_filter(
    X: pd.DataFrame, threshold: float = 0.80, exempt: tuple[str, ...] = ("ntl_mean",)
) -> list[str]:
    """Greedy caret::findCorrelation-style filter (paper Sections 2.2 / A1).

    While any non-exempt pair has |r| > threshold, drop the member of the
    worst pair with the larger mean |r| against all remaining columns.
    `exempt` columns are held out of the filter entirely (the paper holds out
    ntl_mean, which carries the random slope). X-only step, applied once on
    the full sample, mirroring the paper's global filter.
    """
    cols = [c for c in X.columns if c not in ("geoid", "state_fips")]
    corr = X[cols].corr().abs()
    keep = list(cols)
    exempt_set = {e for e in exempt if e in cols}
    while True:
        sub = [c for c in keep if c not in exempt_set]
        if len(sub) < 2:
            break
        c = corr.loc[sub, sub].to_numpy().copy()
        np.fill_diagonal(c, 0.0)
        mx = c.max()
        if mx <= threshold:
            break
        i, j = np.unravel_index(int(np.argmax(c)), c.shape)
        a, b = sub[i], sub[j]
        # Mean |r| computed against the non-exempt candidates only, so the
        # exempt columns never influence which member is dropped (H-06).
        others_a = [x for x in sub if x != a]
        others_b = [x for x in sub if x != b]
        drop = a if corr.loc[a, others_a].mean() >= corr.loc[b, others_b].mean() else b
        keep.remove(drop)
    return keep


class FoldScaler:
    """Median imputation + z-scoring fit on training states only, applied
    frozen to the held-out state (paper Section 2.2 leakage discipline)."""

    def __init__(self, columns):
        self.columns = list(columns)

    def fit(self, X: pd.DataFrame):
        V = X[self.columns]
        self.medians_ = V.median()
        filled = V.fillna(self.medians_)
        self.means_ = filled.mean()
        self.sds_ = filled.std(ddof=0).replace(0.0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        V = X[self.columns].fillna(self.medians_)
        return ((V - self.means_) / self.sds_).to_numpy(dtype=np.float32)
