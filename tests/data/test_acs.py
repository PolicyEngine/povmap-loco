"""Tests for the ACS S1701 poverty parquets (county 5-year, state 1-year)."""

import pandas as pd
from conftest import require_file

from povmap.paths import COUNTIES_META_PARQUET, PROCESSED

COUNTY_PARQUET = PROCESSED / "acs5_county_poverty.parquet"
STATE_PARQUET = PROCESSED / "acs1_state_poverty.parquet"


def test_acs5_county_coverage_and_ranges():
    path = require_file(COUNTY_PARQUET)
    df = pd.read_parquet(path)
    meta = pd.read_parquet(COUNTIES_META_PARQUET)

    assert list(df.columns) == ["geoid", "acs5_rate", "acs5_moe90", "acs5_universe"]
    assert len(df) == 3109
    assert df.geoid.is_unique
    assert set(df.geoid) == set(meta.geoid)

    rates = df.acs5_rate.dropna()
    assert len(rates) >= 3105
    assert (rates > 0).all() and (rates < 0.65).all()

    moes = df.acs5_moe90.dropna()
    assert (moes > 0).all() and (moes < 0.35).all()

    universe = df.acs5_universe.dropna()
    assert (universe > 0).all()
    assert not df[["acs5_rate", "acs5_moe90", "acs5_universe"]].isna().all().any()


def test_acs1_state_coverage_and_ranges():
    path = require_file(STATE_PARQUET)
    df = pd.read_parquet(path)
    meta = pd.read_parquet(COUNTIES_META_PARQUET)

    assert list(df.columns) == [
        "state_fips",
        "acs1_rate",
        "acs1_moe90",
        "acs1_universe",
    ]
    # Every lower-48 state + DC, exactly once each.
    assert len(df) == 49
    assert df.state_fips.is_unique
    assert set(df.state_fips) == set(meta.state_fips)

    # 1-year values exist for every state, including the small ones.
    assert df.acs1_rate.notna().all()
    assert df.acs1_moe90.notna().all()
    assert df.acs1_universe.notna().all()

    assert (df.acs1_rate > 0).all() and (df.acs1_rate < 0.65).all()
    assert (df.acs1_moe90 > 0).all() and (df.acs1_moe90 < 0.35).all()
    assert (df.acs1_universe > 0).all()
