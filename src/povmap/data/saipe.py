"""SAIPE 2022 county and state poverty estimates (Census SAIPE timeseries API).

County file: all-ages poverty rate with 90% CI bounds, the related-children
5-17 rate, and the all-ages poverty universe, one row per county in the
lower-48 + DC universe. State file: all-ages rate + CI + universe for all 51
states (incl. AK/HI; downstream filters to the modeling universe).

Variable names verified against
https://api.census.gov/data/timeseries/poverty/saipe/variables.json:
  SAEPOVRTALL_PT / _LB90 / _UB90  all-ages poverty rate (percent) + 90% CI
  SAEPOVRT5_17R_PT                ages 5-17 in families poverty rate (percent)
  SAEPOVU_ALL                     all-ages poverty universe (count)

LEAKAGE NOTE: county SAIPE values are VALIDATION targets. For a held-out
state they must never enter training, standardization, imputation, tuning,
or raking. The state file carries the only SAIPE margins allowed at
inference for a held-out state.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import requests

from povmap.paths import PROCESSED, RAW, load_counties

API_URL = "https://api.census.gov/data/timeseries/poverty/saipe"
TIME = "2022"
# Fallback if the API is down (not used when the API succeeds):
# https://www2.census.gov/programs-surveys/saipe/datasets/2022/2022-state-and-county/
COUNTY_VARS = [
    "SAEPOVRTALL_PT",
    "SAEPOVRTALL_LB90",
    "SAEPOVRTALL_UB90",
    "SAEPOVRT5_17R_PT",
    "SAEPOVU_ALL",
]
STATE_VARS = [
    "SAEPOVRTALL_PT",
    "SAEPOVRTALL_LB90",
    "SAEPOVRTALL_UB90",
    "SAEPOVU_ALL",
]

COUNTY_PARQUET = PROCESSED / "saipe_county_2022.parquet"
STATE_PARQUET = PROCESSED / "saipe_state_2022.parquet"


def _api_key() -> str | None:
    key = os.environ.get("CENSUS_API_KEY")
    if key:
        return key
    if shutil.which("agent-secret"):
        try:
            out = subprocess.run(
                ["agent-secret", "get", "CENSUS_API_KEY"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None  # keyless Census API requests work at low volume


def _download(variables: list[str], geo: str, dest: Path) -> Path:
    """Fetch one SAIPE query to a raw JSON file; skip if already valid."""
    if dest.exists():
        try:
            rows = json.loads(dest.read_text())
            if rows and rows[0][: len(variables)] == variables and len(rows) > 40:
                return dest
        except (json.JSONDecodeError, IndexError):
            pass  # malformed partial download; re-fetch
    params = {"get": ",".join(variables), "for": geo, "time": TIME}
    key = _api_key()
    if key:
        params["key"] = key
    resp = requests.get(API_URL, params=params, timeout=120)
    resp.raise_for_status()
    rows = resp.json()  # validates JSON before writing
    assert rows[0][: len(variables)] == variables, f"unexpected header {rows[0]}"
    dest.write_text(json.dumps(rows))
    return dest


def fetch(raw_dir: Path | None = None) -> dict[str, Path]:
    raw_dir = Path(raw_dir or RAW / "saipe")
    raw_dir.mkdir(parents=True, exist_ok=True)
    return {
        "county": _download(
            COUNTY_VARS, "county:*", raw_dir / "saipe_county_2022.json"
        ),
        "state": _download(STATE_VARS, "state:*", raw_dir / "saipe_state_2022.json"),
    }


def _frame(path: Path) -> pd.DataFrame:
    rows = json.loads(path.read_text())
    df = pd.DataFrame(rows[1:], columns=rows[0])
    return df


def build(raw_dir: Path | None = None) -> tuple[Path, Path]:
    paths = fetch(raw_dir)
    counties = load_counties(with_geometry=False)[["geoid"]]

    county = _frame(paths["county"])
    county["geoid"] = county["state"] + county["county"]
    county = pd.DataFrame(
        {
            "geoid": county["geoid"],
            "pov_rate_all": pd.to_numeric(county["SAEPOVRTALL_PT"], errors="coerce")
            / 100,
            "pov_rate_all_lb90": pd.to_numeric(
                county["SAEPOVRTALL_LB90"], errors="coerce"
            )
            / 100,
            "pov_rate_all_ub90": pd.to_numeric(
                county["SAEPOVRTALL_UB90"], errors="coerce"
            )
            / 100,
            "pov_rate_517": pd.to_numeric(county["SAEPOVRT5_17R_PT"], errors="coerce")
            / 100,
            "pov_universe_all": pd.to_numeric(
                county["SAEPOVU_ALL"], errors="coerce"
            ).astype("Int64"),
        }
    )
    county = counties.merge(county, on="geoid", how="left")

    state = _frame(paths["state"])
    state = pd.DataFrame(
        {
            "state_fips": state["state"],
            "pov_rate_all": pd.to_numeric(state["SAEPOVRTALL_PT"], errors="coerce")
            / 100,
            "pov_rate_all_lb90": pd.to_numeric(
                state["SAEPOVRTALL_LB90"], errors="coerce"
            )
            / 100,
            "pov_rate_all_ub90": pd.to_numeric(
                state["SAEPOVRTALL_UB90"], errors="coerce"
            )
            / 100,
            "pov_universe_all": pd.to_numeric(
                state["SAEPOVU_ALL"], errors="coerce"
            ).astype("Int64"),
        }
    ).sort_values("state_fips", ignore_index=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    county.to_parquet(COUNTY_PARQUET, index=False)
    state.to_parquet(STATE_PARQUET, index=False)
    return COUNTY_PARQUET, STATE_PARQUET


if __name__ == "__main__":
    county_path, state_path = build()
    county = pd.read_parquet(county_path)
    state = pd.read_parquet(state_path)
    weighted = (county.pov_rate_all * county.pov_universe_all).sum() / (
        county.pov_universe_all.sum()
    )
    print(
        f"{len(county)} counties (missing rates: "
        f"{int(county.pov_rate_all.isna().sum())}, weighted rate "
        f"{weighted:.4f}), {len(state)} states -> {county_path.name}, "
        f"{state_path.name}"
    )
