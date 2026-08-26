"""Tests for the NDVI seasonality feature parquet."""

import pandas as pd
import pytest
from conftest import require_file

from povmap.paths import PROCESSED, load_counties

PARQUET = PROCESSED / "features_ndvi.parquet"
COLUMNS = ["geoid", "ndvi_annual_avg", "ndvi_peak", "ndvi_trough", "ndvi_amplitude"]


@pytest.fixture
def ndvi():
    require_file(PARQUET)
    return pd.read_parquet(PARQUET)


def test_row_count_and_universe(ndvi):
    meta = load_counties(with_geometry=False)
    assert len(ndvi) == 3109
    assert ndvi.geoid.is_unique
    assert set(ndvi.geoid) == set(meta.geoid)


def test_columns(ndvi):
    assert list(ndvi.columns) == COLUMNS


def test_coverage(ndvi):
    for col in COLUMNS[1:]:
        n_valid = ndvi[col].notna().sum()
        assert n_valid >= 3100, f"{col}: only {n_valid} counties covered"
        assert n_valid < 3110  # not all-NaN and sane


def test_value_ranges(ndvi):
    for col in ["ndvi_annual_avg", "ndvi_peak", "ndvi_trough"]:
        vals = ndvi[col].dropna()
        assert vals.between(-0.3, 1.0).all(), f"{col} outside [-0.3, 1]"
    amp = ndvi.ndvi_amplitude.dropna()
    assert (amp >= 0).all()
    assert (amp <= 1.3).all()


def test_peak_trough_consistency(ndvi):
    ok = ndvi.dropna()
    assert (ok.ndvi_peak >= ok.ndvi_annual_avg - 1e-9).all()
    assert (ok.ndvi_trough <= ok.ndvi_annual_avg + 1e-9).all()


def test_vermont_greener_than_clark_nv(ndvi):
    meta = load_counties(with_geometry=False)
    df = ndvi.merge(meta[["geoid", "state_fips"]], on="geoid")
    vermont = df.loc[df.state_fips == "50", "ndvi_annual_avg"]
    clark = df.loc[df.geoid == "32003", "ndvi_annual_avg"].iloc[0]
    assert vermont.notna().all()
    assert vermont.min() > clark
