import numpy as np
import pandas as pd
import pytest
from conftest import require_file

from povmap.paths import PROCESSED

COMPOSITION_COLS = [
    "log_hh_size",
    "n_child",
    "n_elderly",
    "head_age",
    "head_educ_somecoll",
    "head_educ_ba",
    "head_employed",
    "single_parent",
    "head_black",
    "head_hisp",
    "own_home",
    "any_disab",
]

DUMMY_COLS = [
    "head_educ_somecoll",
    "head_educ_ba",
    "head_employed",
    "single_parent",
    "head_black",
    "head_hisp",
    "own_home",
    "any_disab",
]


@pytest.fixture(scope="module")
def cps():
    return pd.read_parquet(require_file(PROCESSED / "cps_households.parquet"))


def test_row_count_and_ids(cps):
    # Interviewed ASEC 2023 households in the lower 48 + DC.
    assert len(cps) == 55289
    assert cps.hh_id.is_unique


def test_state_coverage(cps):
    # Lower 48 + DC, no AK/HI, every state well represented.
    assert cps.state_fips.nunique() == 49
    assert cps.state_fips.str.len().eq(2).all()
    assert not cps.state_fips.isin(["02", "15"]).any()
    assert cps.state_fips.value_counts().min() >= 300


def test_national_official_poverty_rate(cps):
    # Published official poverty rate for 2022 (P60-280): 11.5%.
    rate = (cps.weight * cps.p_cnt).sum() / (cps.weight * cps.u_cnt).sum()
    assert abs(rate - 0.115) < 0.005


def test_weighted_universe_total(cps):
    # ~326M national poverty universe scaled to lower 48 + DC.
    total = (cps.weight * cps.u_cnt).sum()
    assert 310e6 <= total <= 325e6


def test_poverty_count_consistency(cps):
    assert (cps.u_cnt >= cps.p_cnt).all()
    assert (cps.u_cnt_517 >= cps.p_cnt_517).all()
    assert (cps.u_cnt >= cps.u_cnt_517).all()
    assert (cps.u_cnt >= 0).all()


def test_composition_no_nans_and_ranges(cps):
    assert cps[COMPOSITION_COLS].notna().all().all()
    assert cps[DUMMY_COLS].isin([0, 1]).all().all()
    assert cps.head_age.between(15, 85).all()
    assert (cps.log_hh_size >= 0).all()
    assert np.exp(cps.log_hh_size).max() <= 20
    assert (cps.n_child >= 0).all() and cps.n_child.max() <= 15
    assert (cps.n_elderly >= 0).all()
    assert (cps.weight > 0).all()


def test_child_poverty_rate_plausible(cps):
    # Official 5-17 poverty runs a few points above the all-ages rate.
    rate = (cps.weight * cps.p_cnt_517).sum() / (cps.weight * cps.u_cnt_517).sum()
    assert 0.12 <= rate <= 0.18
