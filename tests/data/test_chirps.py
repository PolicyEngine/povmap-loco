"""Tests for the CHIRPS rainfall features parquet."""

import pandas as pd
import pytest
from conftest import require_file

from povmap.paths import COUNTIES_META_PARQUET, PROCESSED

PARQUET = PROCESSED / "features_rainfall.parquet"


@pytest.fixture(scope="module")
def rain():
    require_file(PARQUET)
    return pd.read_parquet(PARQUET)


def test_row_count_and_columns(rain):
    assert len(rain) == 3109
    assert list(rain.columns) == [
        "geoid",
        "rain_mean",
        "rain_min",
        "rain_max",
        "rain_sum",
    ]
    assert rain.geoid.is_unique


def test_covers_every_county(rain):
    meta = pd.read_parquet(COUNTIES_META_PARQUET)
    assert set(rain.geoid) == set(meta.geoid)
    # CHIRPS covers 50S-50N and the northernmost lower-48 county reaches
    # ~49.4N, so every county must have a value — no NaN anywhere.
    assert rain[["rain_mean", "rain_min", "rain_max", "rain_sum"]].notna().all().all()


def test_plausible_ranges(rain):
    # CONUS 5-year mean annual precipitation, mm/yr: deserts ~60-100,
    # Pacific Northwest county means up to ~2500.
    assert rain.rain_mean.between(30, 5000).all()
    assert (rain.rain_min >= 0).all()
    assert (rain.rain_max < 10000).all()
    assert (rain.rain_min <= rain.rain_mean + 1e-6).all()
    assert (rain.rain_mean <= rain.rain_max + 1e-6).all()
    assert (rain.rain_sum > 0).all()


def test_gulf_coast_wetter_than_nevada(rain):
    d = rain.set_index("geoid")
    mobile = d.loc["01097", "rain_mean"]  # Mobile, AL
    clark = d.loc["32003", "rain_mean"]  # Clark, NV (Las Vegas)
    assert mobile > clark
    assert mobile > 1000  # Gulf Coast: well over a meter of rain a year
    assert clark < 500  # Mojave desert county
