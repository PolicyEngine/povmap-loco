import pandas as pd
from conftest import require_file

from povmap.paths import PROCESSED, load_counties

PARQUET = PROCESSED / "features_climate.parquet"
FLORIDA = "12"
NORTH_DAKOTA = "38"


def _load():
    require_file(PARQUET)
    df = pd.read_parquet(PARQUET)
    meta = load_counties(with_geometry=False)
    return df, meta


def test_row_count_and_universe():
    df, meta = _load()
    assert len(df) == 3109
    assert list(df.columns) == ["geoid", "tavg_annual_mean", "tavg_seasonal_range"]
    assert df["geoid"].is_unique
    assert set(df["geoid"]) == set(meta["geoid"])


def test_coverage():
    df, _ = _load()
    for col in ["tavg_annual_mean", "tavg_seasonal_range"]:
        assert df[col].notna().sum() >= 3100, f"{col} covers too few counties"


def test_plausible_ranges():
    df, _ = _load()
    annual = df["tavg_annual_mean"].dropna()
    rng = df["tavg_seasonal_range"].dropna()
    # Lower-48 county annual mean temperature, degrees C.
    assert annual.between(-10, 32).all()
    # Seasonal range (hottest minus coldest season) is positive and bounded.
    assert (rng > 0).all()
    assert (rng < 45).all()


def test_florida_warmer_than_north_dakota():
    df, meta = _load()
    merged = df.merge(meta[["geoid", "state_fips"]], on="geoid")
    fl = merged[merged["state_fips"] == FLORIDA]["tavg_annual_mean"].dropna()
    nd = merged[merged["state_fips"] == NORTH_DAKOTA]["tavg_annual_mean"].dropna()
    assert len(fl) > 0 and len(nd) > 0
    assert fl.mean() > nd.mean()
    # Every Florida county is warmer than every North Dakota county.
    assert fl.min() > nd.max()


def test_seasonal_range_larger_in_north_dakota_than_florida():
    df, meta = _load()
    merged = df.merge(meta[["geoid", "state_fips"]], on="geoid")
    fl = merged[merged["state_fips"] == FLORIDA]["tavg_seasonal_range"].dropna()
    nd = merged[merged["state_fips"] == NORTH_DAKOTA]["tavg_seasonal_range"].dropna()
    assert len(fl) > 0 and len(nd) > 0
    assert nd.mean() > fl.mean()
    # Every North Dakota county swings more than every Florida county.
    assert nd.min() > fl.max()
