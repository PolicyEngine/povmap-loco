"""Tests for features_population.parquet (WorldPop USA 2020 1km)."""

import pandas as pd
from conftest import require_file

from povmap.paths import COUNTIES_META_PARQUET, PROCESSED

PARQUET = PROCESSED / "features_population.parquet"


def load():
    require_file(PARQUET)
    return pd.read_parquet(PARQUET)


def test_row_count_and_geoids():
    df = load()
    assert len(df) == 3109
    assert df["geoid"].is_unique
    meta = pd.read_parquet(COUNTIES_META_PARQUET)
    assert set(df["geoid"]) == set(meta["geoid"])
    assert df["geoid"].str.len().eq(5).all()


def test_columns():
    df = load()
    assert list(df.columns) == ["geoid", "pop_sum", "pop_mean", "pop_min", "pop_max"]


def test_coverage():
    df = load()
    # DESIGN.md contract: >= 3,100 of the 3,109 counties covered, no all-NaN cols.
    assert df["pop_sum"].notna().sum() >= 3100
    for col in ["pop_sum", "pop_mean", "pop_min", "pop_max"]:
        assert df[col].notna().any(), f"{col} is all-NaN"


def test_total_population_sane():
    df = load()
    total = df["pop_sum"].sum()
    # Lower 48 + DC, 2020: within 10% of 325M.
    assert abs(total - 325_000_000) / 325_000_000 < 0.10, f"total {total:,.0f}"


def test_los_angeles():
    df = load()
    la = df.loc[df["geoid"] == "06037", "pop_sum"].iloc[0]
    assert la > 8_000_000, f"LA County pop_sum {la:,.0f}"


def test_plausible_ranges():
    df = load()
    ok = df.dropna(subset=["pop_sum"])
    assert (ok["pop_sum"] > 0).all()
    assert (ok["pop_min"] >= 0).all()
    # Densest 1km cell in the US is ~44k people; 100k would mean broken units.
    assert (ok["pop_max"] < 100_000).all()
    assert (ok["pop_min"] <= ok["pop_mean"]).all()
    assert (ok["pop_mean"] <= ok["pop_max"]).all()
