import pandas as pd
from conftest import require_file

from povmap.paths import PROCESSED


def load():
    return pd.read_parquet(require_file(PROCESSED / "features_elevation.parquet"))


def test_row_count_and_schema():
    df = load()
    assert len(df) == 3109
    assert list(df.columns) == ["geoid", "elev_mean", "elev_min", "elev_max"]
    assert df.geoid.is_unique
    assert (df.geoid.str.len() == 5).all()


def test_coverage():
    df = load()
    for col in ["elev_mean", "elev_min", "elev_max"]:
        assert df[col].notna().sum() >= 3100, f"{col} coverage too low"


def test_value_ranges():
    df = load()
    ok = df.dropna()
    # Lower 48: lowest land is Death Valley (-86 m); highest is Mt Whitney (4421 m).
    assert ok.elev_min.min() >= -100
    assert ok.elev_max.max() <= 4500
    assert (ok.elev_min <= ok.elev_mean).all()
    assert (ok.elev_mean <= ok.elev_max).all()


def test_known_counties():
    df = load().set_index("geoid")
    # Lake County, CO (08065): entirely high Rockies, mean well above 2500 m.
    assert df.loc["08065", "elev_mean"] > 2500
    # Inyo County, CA (06027) contains Death Valley: county min below sea level.
    assert df.loc["06027", "elev_min"] < -50
    # Coastal/low-lying counties sit near sea level.
    assert df.loc["12087", "elev_mean"] < 50  # Monroe, FL (Keys)
    assert df.loc["51810", "elev_mean"] < 50  # Virginia Beach, VA
