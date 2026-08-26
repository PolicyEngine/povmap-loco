"""Tests for the GHSL built-up surface county features."""

import pandas as pd
from conftest import require_file

from povmap.paths import COUNTIES_META_PARQUET, PROCESSED

PARQUET = PROCESSED / "features_builtup.parquet"
COLUMNS = ["geoid", "built_sum", "built_mean", "built_min", "built_max"]
CELL_M2 = 1_000_000  # documented per-cell value cap: 1 km cell fully built


def load():
    require_file(PARQUET)
    return pd.read_parquet(PARQUET)


def test_row_count_and_universe():
    df = load()
    meta = pd.read_parquet(COUNTIES_META_PARQUET)
    assert list(df.columns) == COLUMNS
    assert len(df) == len(meta) == 3109
    assert df["geoid"].is_unique
    assert set(df["geoid"]) == set(meta["geoid"])


def test_coverage():
    df = load()
    assert df[COLUMNS[1:]].notna().all(axis=1).sum() >= 3100
    assert not df[COLUMNS[1:]].isna().all().any()  # no all-NaN columns


def test_plausible_ranges():
    df = load()
    vals = df[COLUMNS[1:]].dropna()
    assert (vals >= 0).all().all()  # no negative built-up surface
    assert (df["built_max"].dropna() <= CELL_M2).all()
    assert (df["built_min"] <= df["built_mean"]).all()
    assert (df["built_mean"] <= df["built_max"]).all()
    assert (df["built_sum"].dropna() > 0).all()  # every county has some built-up


def test_dense_vs_empty_county():
    df = load().set_index("geoid")
    # New York County NY (Manhattan) vs Loving County TX (least-populous US county)
    assert df.loc["36061", "built_sum"] > df.loc["48301", "built_sum"]
