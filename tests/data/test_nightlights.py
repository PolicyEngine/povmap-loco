import pandas as pd
from conftest import require_file

from povmap.paths import PROCESSED

PARQUET = PROCESSED / "features_nightlights.parquet"
FEATURES = ["ntl_mean", "ntl_min", "ntl_max", "ntl_sum"]


def load():
    return pd.read_parquet(require_file(PARQUET))


def test_schema_and_row_count():
    df = load()
    assert list(df.columns) == ["geoid", *FEATURES]
    assert len(df) == 3109
    assert df.geoid.is_unique
    assert (df.geoid.str.len() == 5).all()


def test_coverage():
    df = load()
    # All 3,109 counties should have zonal stats (contract floor: 3,100).
    assert df["ntl_mean"].notna().sum() >= 3100
    for col in FEATURES:
        assert df[col].notna().any(), f"{col} is all-NaN"


def test_plausible_ranges():
    df = load()
    # Radiance (nW/cm^2/sr): non-negative after the source's noise removal.
    assert (df.ntl_min.dropna() >= 0).all()
    assert (df.ntl_mean.dropna() > 0).all()
    # Strictly positive on average, but rural-dominated: mean of county
    # means sits well below urban-core levels.
    assert 0.1 < df.ntl_mean.mean() < 50
    # Even Times Square stays far below 10,000 nW/cm^2/sr.
    assert df.ntl_max.max() < 10_000
    assert (df.ntl_sum.dropna() >= 0).all()
    # Internal consistency of the zonal stats.
    ok = df.dropna()
    assert (ok.ntl_min <= ok.ntl_mean + 1e-6).all()
    assert (ok.ntl_mean <= ok.ntl_max + 1e-6).all()


def test_urban_brighter_than_rural():
    df = load().set_index("geoid")
    # New York County, NY vs Loving County, TX (oil-field flaring keeps
    # Loving nonzero, but Manhattan should dominate by an order of magnitude).
    assert df.loc["36061", "ntl_mean"] > df.loc["48301", "ntl_mean"]
    assert df.loc["36061", "ntl_mean"] > 20
