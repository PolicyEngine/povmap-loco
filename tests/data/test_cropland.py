"""Tests for the cropland feature (Annual NLCD 2021 cultivated crops)."""

import pandas as pd
import pytest
from conftest import require_file

from povmap.paths import PROCESSED, load_counties

PARQUET = PROCESSED / "features_cropland.parquet"


@pytest.fixture(scope="module")
def crop():
    require_file(PARQUET)
    return pd.read_parquet(PARQUET)


def test_row_count_matches_county_universe(crop):
    meta = load_counties(with_geometry=False)
    assert len(crop) == len(meta) == 3109
    assert crop.geoid.is_unique
    assert set(crop.geoid) == set(meta.geoid)


def test_coverage(crop):
    assert crop.crop_mean.notna().sum() >= 3100
    for col in crop.columns:
        assert crop[col].notna().any(), f"all-NaN column {col}"


def test_plausible_ranges(crop):
    vals = crop.crop_mean.dropna()
    assert (vals >= 0).all()
    assert (vals <= 100).all()
    # Some counties are heavily cultivated, most of the country is not.
    assert vals.max() > 50
    assert vals.median() < 50
    sums = crop.crop_sum.dropna()
    assert (sums >= 0).all()


def test_iowa_far_above_nevada(crop):
    ia = crop[crop.geoid.str.startswith("19")].crop_mean.mean()
    nv = crop[crop.geoid.str.startswith("32")].crop_mean.mean()
    assert ia > 30
    assert nv < 5
    assert ia > 10 * nv
