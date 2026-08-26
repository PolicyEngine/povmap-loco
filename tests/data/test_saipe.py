import pandas as pd
import pytest
from conftest import require_file

from povmap.paths import EXCLUDED_STATE_FIPS, PROCESSED, load_counties


@pytest.fixture
def county():
    return pd.read_parquet(require_file(PROCESSED / "saipe_county_2022.parquet"))


@pytest.fixture
def state():
    return pd.read_parquet(require_file(PROCESSED / "saipe_state_2022.parquet"))


def test_county_universe(county):
    universe = load_counties(with_geometry=False)
    assert len(county) == 3109
    assert county.geoid.is_unique
    assert set(county.geoid) == set(universe.geoid)
    assert "11001" in set(county.geoid)  # DC


def test_county_no_missing_rates(county):
    rate_cols = [
        "pov_rate_all",
        "pov_rate_all_lb90",
        "pov_rate_all_ub90",
        "pov_rate_517",
    ]
    assert county[rate_cols].notna().all().all()
    assert county.pov_universe_all.notna().all()


def test_county_plausible_ranges(county):
    for col in ["pov_rate_all", "pov_rate_517"]:
        assert county[col].between(0.005, 0.6, inclusive="neither").all(), col
    assert (county.pov_rate_all_lb90 >= 0).all()
    assert (county.pov_rate_all_ub90 < 0.7).all()
    assert (county.pov_rate_all_lb90 <= county.pov_rate_all).all()
    assert (county.pov_rate_all <= county.pov_rate_all_ub90).all()
    assert (county.pov_universe_all > 0).all()


def test_county_weighted_national_rate(county):
    weighted = (county.pov_rate_all * county.pov_universe_all).sum() / (
        county.pov_universe_all.sum()
    )
    # SAIPE 2022 US all-ages rate is 12.6%; lower 48 + DC lands ~0.1260.
    assert abs(weighted - 0.126) < 0.01


def test_state_file(state):
    universe_states = set(load_counties(with_geometry=False).state_fips)
    assert state.state_fips.is_unique
    assert universe_states <= set(state.state_fips)  # lower 48 + DC covered
    assert len(state) == 51  # all states + DC (AK/HI kept; filter downstream)
    assert state.pov_rate_all.between(0.005, 0.6, inclusive="neither").all()
    assert (state.pov_rate_all_lb90 <= state.pov_rate_all).all()
    assert (state.pov_rate_all <= state.pov_rate_all_ub90).all()
    assert (state.pov_universe_all > 0).all()
    assert not EXCLUDED_STATE_FIPS & universe_states
