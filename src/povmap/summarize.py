"""Aggregate fold outputs into paper-mirroring panels (Table 2 ladder etc.)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from povmap.paths import PROCESSED

METHODS = ("micro", "beta", "rf")
X_BUDGET = 0.30

# Paper panel values (SSA, 11 folds) for side-by-side context — different
# geography and benchmark, NOT directly comparable; shown as reference points.
# From a preliminary draft ("do not cite"); values may move.
PAPER = {
    "pop_recall": {"transfer_beta": 0.415, "transfer_rf": 0.413, "instate": 0.438,
                   "C030": 0.470, "lottery": 0.300, "arith": 0.598},
    "spearman_full": 0.651,
    "spearman_tail40": 0.205,
    "dispersion_ratio": 0.65,
    "gini_pred": 0.14,
    "gini_actual": 0.24,
    "mae_anchored": 0.139,
    "conformal_coverage": 0.892,
    "conformal_width": 0.56,
}


def load_run(out_dir: Path):
    folds = sorted((Path(out_dir) / "folds").glob("*_metrics.parquet"))
    preds = sorted((Path(out_dir) / "folds").glob("*_preds.parquet"))
    if not folds:
        raise FileNotFoundError(f"no fold outputs in {out_dir}")
    return (
        pd.concat([pd.read_parquet(f) for f in folds], ignore_index=True),
        pd.concat([pd.read_parquet(f) for f in preds], ignore_index=True),
    )


def add_conformal(preds_all: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
    """Per-fold LOCO-conformal coverage/width per method (paper Section 2.5).

    Calibration set for fold h = pooled anchored absolute residuals (vs SAIPE)
    of every other fold's held-out predictions.
    """
    from povmap.uncertainty import conformal_halfwidth, interval_coverage_width

    rows = []
    states = sorted(preds_all.state.unique())
    for method in METHODS:
        if method not in preds_all.columns:
            continue
        res = {
            s: np.abs(
                preds_all.loc[preds_all.state == s, method].to_numpy()
                - preds_all.loc[preds_all.state == s, "saipe"].to_numpy()
            )
            for s in states
        }
        for h in states:
            pool = np.concatenate([res[j] for j in states if j != h])
            q = conformal_halfwidth(pool, alpha=alpha)
            sub = preds_all[preds_all.state == h]
            cw = interval_coverage_width(
                sub[method].to_numpy(), sub["saipe"].to_numpy(), q
            )
            rows.append(
                {
                    "state": h,
                    "method": method,
                    "conformal_q": q,
                    "conformal_coverage": cw["coverage"],
                    "conformal_width": cw["mean_width"],
                }
            )
    return pd.DataFrame(rows)


def noise_ceilings(preds_all: pd.DataFrame) -> pd.DataFrame:
    """Benchmark-noise ceilings per fold from published MOEs/CIs.

    ACS 5-year: published 90% MOE. SAIPE: (ub90 - lb90)/2 as the 90% MOE.
    The ceiling is what a PERFECT method would score against a benchmark this
    noisy — the honest upper reference for every comparison.
    """
    from povmap.uncertainty import benchmark_noise_ceiling

    acs5 = pd.read_parquet(PROCESSED / "acs5_county_poverty.parquet")
    saipe = pd.read_parquet(PROCESSED / "saipe_county_2022.parquet")
    saipe["saipe_moe90"] = (saipe.pov_rate_all_ub90 - saipe.pov_rate_all_lb90) / 2
    geo = preds_all[["geoid", "state", "pop_metric"]].drop_duplicates("geoid")
    df = geo.merge(acs5, on="geoid", how="left").merge(
        saipe[["geoid", "pov_rate_all", "saipe_moe90"]], on="geoid", how="left"
    )
    rows = []
    for s, sub in df.groupby("state"):
        for bench, rate_col, moe_col in (
            ("acs5", "acs5_rate", "acs5_moe90"),
            ("saipe", "pov_rate_all", "saipe_moe90"),
        ):
            rate = sub[rate_col].to_numpy(float)
            moe = sub[moe_col].to_numpy(float)
            if not np.isfinite(rate).all() or not np.isfinite(moe).all():
                continue
            out = benchmark_noise_ceiling(
                rate, moe, sub["pop_metric"].to_numpy(float), x=X_BUDGET
            )
            rows.append({"state": s, "benchmark": bench, **out})
    return pd.DataFrame(rows)


def panel_means(
    metrics_all: pd.DataFrame, core_min: int = 25
) -> dict[str, pd.DataFrame]:
    """Unweighted fold means (paper's panel averages), all folds and core."""
    out = {}
    for name, sub in (
        ("all", metrics_all),
        ("core", metrics_all[metrics_all.n_counties >= core_min]),
    ):
        num = sub.drop(columns=["state"]).groupby("method").mean(numeric_only=True)
        num["n_folds"] = sub.groupby("method")["state"].count()
        out[name] = num
    return out


def ladder_table(metrics_all: pd.DataFrame, core_min: int = 25) -> pd.DataFrame:
    """The Table 2 information ladder: pop-weighted recall at X=0.30."""
    rows = []
    sub = metrics_all[metrics_all.n_counties >= core_min]
    c030 = sub.groupby("state")["saipe_C030"].first()
    arith = sub.groupby("state")["saipe_arith_ceiling"].first()

    def add(label, val, n):
        gain = (val - X_BUDGET) / (c030.mean() - X_BUDGET)
        rows.append(
            {"data_available": label, "poor_reached": val,
             "share_achievable_gain": gain, "n_folds": n}
        )

    add("SAIPE map (perfect, C(0.30))", c030.mean(), len(c030))
    for label, method in (
        ("In-state remote sensing (beta)", "beta_instate"),
        ("In-state remote sensing (RF)", "rf_instate"),
        ("Micro allocation transfer (LOCO)", "micro"),
        ("Area transfer, beta multilevel (LOCO)", "beta"),
        ("Area transfer, random forest (LOCO)", "rf"),
    ):
        m = sub[sub.method == method]
        if len(m):
            add(label, m["saipe_pop_recall"].mean(), len(m))
    add("No targeting (lottery)", X_BUDGET, len(c030))
    rows.append(
        {"data_available": "Arithmetic ceiling min(1, X/p)",
         "poor_reached": arith.mean(), "share_achievable_gain": np.nan,
         "n_folds": len(arith)}
    )
    return pd.DataFrame(rows)


def summarize(out_dir: Path, core_min: int = 25) -> Path:
    out_dir = Path(out_dir)
    metrics_all, preds_all = load_run(out_dir)
    conf = add_conformal(preds_all)
    noise = noise_ceilings(preds_all)
    metrics_all = metrics_all.merge(conf, on=["state", "method"], how="left")
    metrics_all.to_parquet(out_dir / "metrics_all.parquet")
    noise.to_parquet(out_dir / "noise_ceilings.parquet")
    ladder = ladder_table(metrics_all, core_min)
    ladder.to_parquet(out_dir / "ladder.parquet")
    panels = panel_means(metrics_all, core_min)
    for k, v in panels.items():
        v.to_parquet(out_dir / f"panel_{k}.parquet")
    lines = ["# LOCO run summary\n"]
    lines.append(f"Folds: {metrics_all.state.nunique()}; core (n>={core_min} "
                 f"counties): {metrics_all[metrics_all.n_counties >= core_min].state.nunique()}\n")
    lines.append("## Information ladder (pop-weighted recall at X=0.30, core panel)\n")
    lines.append(ladder.to_markdown(index=False))
    lines.append("\n\n## Panel means (core)\n")
    keep = [c for c in panels["core"].columns if c.startswith(("saipe_", "conformal_"))]
    lines.append(panels["core"][keep].T.to_markdown())
    lines.append("\n\n## Benchmark noise ceilings (fold means)\n")
    lines.append(noise.groupby("benchmark").mean(numeric_only=True).to_markdown())
    (out_dir / "summary.md").write_text("\n".join(lines))
    return out_dir / "summary.md"


if __name__ == "__main__":
    import sys

    print(summarize(Path(sys.argv[1])))
