"""LOCO fold runner — the evaluation harness.

Leakage discipline (see DESIGN.md, enforced here):
- For held-out state s, training uses ONLY counties with state_fips != s.
- Feature scaler (means/SDs/imputation medians) fit on training counties only,
  frozen, applied to s (paper Section 2.2).
- The ONLY state-s inputs at inference: county features, WorldPop county
  population, and the state-level ACS 1-year poverty rate (the anchor).
- SAIPE and ACS county values of state s are touched exclusively by metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from povmap import metrics as M
from povmap.anchor import anchor_logit_shift
from povmap.features import FoldScaler, correlation_filter, load_feature_matrix
from povmap.paths import PROCESSED, RESULTS

X_BUDGET = 0.30
CORE_MIN_COUNTIES = 25

# CPS composition columns used by the micro model (demographics only).
Z_COLS = [
    "log_hh_size",
    "n_child",
    "n_elderly",
    "head_age",
    "head_educ_somecoll",
    "head_educ_ba",
    "head_employed",
    "single_parent",
    "head_black",
    "head_hisp",
    "own_home",
    "any_disab",
]


@dataclass
class Dataset:
    df: pd.DataFrame  # county-level: features + benchmarks + pops
    feature_cols: list[str]
    ntl_col: str
    acs1_state: pd.DataFrame  # state_fips -> anchor rate
    cps: dict | None  # pool arrays for the micro model
    states: list[str] = field(default_factory=list)


def build_dataset(with_cps: bool = True) -> Dataset:
    feats = load_feature_matrix()
    kept = correlation_filter(feats, threshold=0.80, exempt=("ntl_mean",))

    saipe = pd.read_parquet(PROCESSED / "saipe_county_2022.parquet")
    acs5 = pd.read_parquet(PROCESSED / "acs5_county_poverty.parquet")
    acs1 = pd.read_parquet(PROCESSED / "acs1_state_poverty.parquet")

    df = feats.merge(saipe, on="geoid", how="left", validate="1:1")
    df = df.merge(acs5, on="geoid", how="left", validate="1:1")
    if df["pov_rate_all"].isna().any():
        missing = df.loc[df.pov_rate_all.isna(), "geoid"].tolist()
        raise ValueError(f"SAIPE missing for {len(missing)} counties: {missing[:5]}")

    # Model-side population (WorldPop; satellite stack). Validation-side
    # population for metric weighting: SAIPE poverty universe.
    if df["pop_sum"].isna().any():
        n = int(df.pop_sum.isna().sum())
        raise ValueError(f"WorldPop pop_sum missing for {n} counties")

    cps = _load_cps_pool() if with_cps else None
    states = sorted(s for s in df.state_fips.unique() if s != "11")  # DC train-only
    return Dataset(
        df=df,
        feature_cols=kept,
        ntl_col="ntl_mean",
        acs1_state=acs1,
        cps=cps,
        states=states,
    )


def _load_cps_pool() -> dict:
    hh = pd.read_parquet(PROCESSED / "cps_households.parquet")
    z = hh[Z_COLS].to_numpy(dtype=np.float32)
    # Standardize once on the fixed national pool (no county information).
    z = (z - z.mean(axis=0)) / np.where(z.std(axis=0) == 0, 1, z.std(axis=0))
    return {
        "Z": z,
        "d": hh["weight"].to_numpy(dtype=np.float32),
        "u_cnt": hh["u_cnt"].to_numpy(dtype=np.float32),
        "p_cnt": hh["p_cnt"].to_numpy(dtype=np.float32),
        "u_cnt_517": hh.get("u_cnt_517", pd.Series(np.zeros(len(hh)))).to_numpy(
            dtype=np.float32
        ),
        "p_cnt_517": hh.get("p_cnt_517", pd.Series(np.zeros(len(hh)))).to_numpy(
            dtype=np.float32
        ),
        "state_fips": hh["state_fips"].to_numpy(),
    }


def _score(pred, actual, pop, prefix: str) -> dict:
    out = {}
    d = M.mse_decomposition(pred, actual)
    out.update({f"{prefix}_{k}": v for k, v in d.items()})
    out[f"{prefix}_spearman_full"] = M.spearman_full(pred, actual)
    out[f"{prefix}_spearman_tail40"] = M.spearman_tail40(pred, actual)
    out[f"{prefix}_dispersion_ratio"] = M.dispersion_ratio(pred, actual)
    out[f"{prefix}_gini_pred"] = M.area_gini(pred)
    out[f"{prefix}_area_recall"] = M.area_recall_at(pred, actual, x=X_BUDGET)
    rec = M.pop_recall_at(pred, actual, pop, x=X_BUDGET)
    out[f"{prefix}_pop_recall"] = rec
    ceil = M.concentration_ceiling(actual, pop, x=X_BUDGET)
    out[f"{prefix}_attainment"] = M.attainment(rec, X_BUDGET, ceil)
    out[f"{prefix}_pearson"] = float(np.corrcoef(pred, actual)[0, 1])
    return out


def run_fold(state: str, ds: Dataset, cfg: dict | None = None) -> dict:
    """Run every estimator for one held-out state; return preds + metrics."""
    cfg = cfg or {}
    if state == "11":
        raise ValueError("DC is training-only — never a held-out fold (H-04)")
    seed = int(cfg.get("seed", 0))  # one fold seed, threaded everywhere (H-05)
    if not cfg.get("skip_area"):
        from povmap.area_model import (
            BetaMultilevel,
            fit_rf,
            in_state_reference,
            tune_mtry_inner_loco,
        )
    df = ds.df
    train = df[df.state_fips != state].reset_index(drop=True)
    test = df[df.state_fips == state].reset_index(drop=True)
    n_te = len(test)

    scaler = FoldScaler(ds.feature_cols).fit(train)
    Xtr, Xte = scaler.transform(train), scaler.transform(test)
    ntl_idx = ds.feature_cols.index(ds.ntl_col)
    ytr = train["pov_rate_all"].to_numpy(float)
    y_saipe = test["pov_rate_all"].to_numpy(float)
    y_acs5 = test["acs5_rate"].to_numpy(float)

    # 1/n_s state weighting for training.
    n_by_state = train.groupby("state_fips")["geoid"].transform("count").to_numpy()
    w_tr = 1.0 / n_by_state
    state_ids_tr = train["state_fips"].to_numpy()

    wpop_te = test["pop_sum"].to_numpy(float)  # WorldPop (model-side)
    mpop_te = test["pov_universe_all"].to_numpy(float)  # SAIPE universe (metrics)

    arow = ds.acs1_state.loc[ds.acs1_state.state_fips == state]
    if len(arow) != 1:
        raise ValueError(f"no ACS1 anchor for state {state}")
    anchor_target = float(arow["acs1_rate"].iloc[0])

    preds: dict[str, np.ndarray] = {}

    diag: dict = {"seed": seed}
    if not cfg.get("skip_area"):
        # --- Area-level: beta multilevel (paper primary) ---
        bm = BetaMultilevel(seed=seed)
        bm.fit(Xtr, ytr, state_ids_tr, ntl_idx=ntl_idx, weights=w_tr)
        raw_beta = np.asarray(bm.transfer_predict(Xte, n_draws=5000, seed=seed))
        preds["beta_raw"] = raw_beta
        preds["beta"] = anchor_logit_shift(raw_beta, wpop_te, anchor_target)
        diag.update(
            beta_spec=bm.spec_used,
            beta_sigma_u=bm.sigma_u_,
            beta_sigma_v=bm.sigma_v_,
            beta_fallback=bm.fallback_reason_ or "",
        )

        # --- Area-level: random forest (paper alternative) ---
        mtry = tune_mtry_inner_loco(
            Xtr, ytr, state_ids_tr, n_inner=cfg.get("n_inner", 10), seed=seed
        )
        rf = fit_rf(Xtr, ytr, sample_weight=w_tr, max_features=mtry, seed=seed)
        raw_rf = rf.predict(Xte)
        preds["rf_raw"] = raw_rf
        preds["rf"] = anchor_logit_shift(raw_rf, wpop_te, anchor_target)
        diag["rf_mtry"] = mtry

    # --- Micro allocation (the idea under test) ---
    lam_used = np.nan
    if ds.cps is not None:
        from povmap.micro_model import MicroAllocator, tune_lambda

        cps = ds.cps
        state_codes_tr = pd.factorize(state_ids_tr)[0]
        wpop_tr = train["pop_sum"].to_numpy(float)
        lam = cfg.get("lam")
        if lam is None:
            # Per-outer-fold inner-LOCO tuning over training states only —
            # same discipline as the paper's per-fold mtry tuning.
            lam, _ = tune_lambda(
                cps["Z"],
                cps["d"],
                cps["u_cnt"],
                cps["p_cnt"],
                Xtr,
                ytr,
                wpop_tr,
                state_codes_tr,
                grid=cfg.get("lam_grid", (1e-5, 1e-4, 1e-3)),
                n_inner=cfg.get("lam_n_inner", 4),
                seed=seed,
                hh_subsample=cfg.get("lam_hh_subsample", 20000),
                max_iter=cfg.get("lam_max_iter", 300),
            )
        lam_used = lam
        alloc = MicroAllocator(
            n_features=Xtr.shape[1], n_z=cps["Z"].shape[1], seed=seed
        )
        alloc.fit(
            cps["Z"],
            cps["d"],
            cps["u_cnt"],
            cps["p_cnt"],
            Xtr,
            ytr,
            wpop_tr,
            state_codes_tr,
            lam=lam,
            hh_subsample=cfg.get("hh_subsample"),
            seed=seed,
        )
        raw_micro = np.asarray(alloc.predict_rates(Xte))
        preds["micro_raw"] = raw_micro
        preds["micro"] = anchor_logit_shift(raw_micro, wpop_te, anchor_target)

    # --- In-state references (paper's in-country reference) ---
    if n_te >= CORE_MIN_COUNTIES and not cfg.get("skip_area"):
        ref = in_state_reference(
            X_raw=test[ds.feature_cols],
            y=y_saipe,
            ntl_col=ds.ntl_col,
            pop=wpop_te,
            seed=seed,
        )
        # H-03: the canonical in-state methods are anchored like every
        # other ladder method (rank metrics invariant; level metrics not).
        preds["beta_instate_raw"] = np.asarray(ref["beta"])
        preds["beta_instate"] = anchor_logit_shift(
            ref["beta"], wpop_te, anchor_target
        )
        preds["rf_instate_raw"] = np.asarray(ref["rf"])
        preds["rf_instate"] = anchor_logit_shift(ref["rf"], wpop_te, anchor_target)
        diag["instate_beta_fallbacks"] = len(ref["notes"])

    # --- Metrics ---
    rows = []
    fold_common = {
        "state": state,
        "n_counties": n_te,
        "anchor_target": anchor_target,
        "lam_used": lam_used,
        **diag,
        "saipe_gini_actual": M.area_gini(y_saipe),
        "saipe_C030": M.concentration_ceiling(y_saipe, mpop_te, x=X_BUDGET),
        "saipe_arith_ceiling": M.arithmetic_ceiling(y_saipe, mpop_te, x=X_BUDGET),
        "acs5_C030": M.concentration_ceiling(y_acs5, mpop_te, x=X_BUDGET)
        if np.isfinite(y_acs5).all()
        else np.nan,
    }
    for method, p in preds.items():
        row = {"method": method, **fold_common}
        row.update(_score(p, y_saipe, mpop_te, "saipe"))
        if np.isfinite(y_acs5).all():
            row.update(_score(p, y_acs5, mpop_te, "acs5"))
        rows.append(row)

    pred_df = pd.DataFrame({"geoid": test.geoid, "state": state})
    for k, v in preds.items():
        pred_df[k] = v
    pred_df["saipe"] = y_saipe
    pred_df["acs5"] = y_acs5
    pred_df["pop_metric"] = mpop_te
    pred_df["pop_worldpop"] = wpop_te

    return {"state": state, "preds": pred_df, "metrics": pd.DataFrame(rows)}


def run_all(
    states: list[str] | None = None,
    out_dir: Path | None = None,
    cfg: dict | None = None,
    with_cps: bool = True,
    force: bool = False,
) -> None:
    """Run folds with per-fold checkpointing (resumable)."""
    out_dir = Path(out_dir or RESULTS / "run1")
    (out_dir / "folds").mkdir(parents=True, exist_ok=True)
    ds = build_dataset(with_cps=with_cps)
    todo = states or ds.states
    bad = [s for s in todo if s not in ds.states]
    if bad:
        raise ValueError(f"invalid fold states {bad} (DC and non-panel excluded)")
    print(f"{len(ds.feature_cols)} features kept: {ds.feature_cols}")
    (out_dir / "feature_cols.json").write_text(json.dumps(ds.feature_cols, indent=1))
    # H-05: record the run configuration next to the checkpoints so cached
    # folds are attributable to a configuration.
    (out_dir / "run_config.json").write_text(
        json.dumps({k: repr(v) for k, v in sorted((cfg or {}).items())}, indent=1)
    )
    for i, s in enumerate(todo):
        fp = out_dir / "folds" / f"{s}_preds.parquet"
        fm = out_dir / "folds" / f"{s}_metrics.parquet"
        if fp.exists() and fm.exists() and not force:
            print(f"[{i + 1}/{len(todo)}] {s}: cached")
            continue
        res = run_fold(s, ds, cfg)
        res["preds"].to_parquet(fp)
        res["metrics"].to_parquet(fm)
        m = res["metrics"].set_index("method")
        line = " ".join(
            f"{meth}:rec={m.loc[meth, 'saipe_pop_recall']:.3f}"
            for meth in ("beta", "rf", "micro")
            if meth in m.index
        )
        print(
            f"[{i + 1}/{len(todo)}] {s} n={len(res['preds'])} "
            f"C={m['saipe_C030'].iloc[0]:.3f} {line}",
            flush=True,
        )


if __name__ == "__main__":
    import sys

    run_all(states=sys.argv[1:] or None)
