"""ACS S1701 poverty: 2018-2022 5-year county rates + 2022 1-year state rates.

Source: Census Bureau ACS subject table S1701 ("Poverty Status in the Past
12 Months") via the Census Data API, vintage 2022:
- county file: dataset acs/acs5/subject (2018-2022 5-year), for=county:*
- state file:  dataset acs/acs1/subject (2022 1-year), for=state:*

Variables (labels verified against the API's own variable metadata, copies
saved in data/raw/acs/):
- S1701_C03_001E  Estimate!!Percent below poverty level!!Population for whom
                  poverty status is determined
- S1701_C03_001M  its margin of error (ACS publishes MOEs at the 90 percent
                  confidence level)
- S1701_C01_001E  Estimate!!Total!!Population for whom poverty status is
                  determined (the poverty universe)

Percent values are converted to fractions (divide by 100). Census "jam"
sentinels (e.g. -666666666 for unavailable, -555555555 for suppressed MOEs)
and negative percents become NaN.

Leakage note: the county file is VALIDATION ONLY for a held-out state. The
1-year state file is an allowed inference-time margin (see CLAUDE.md).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from povmap.paths import COUNTIES_META_PARQUET, PROCESSED, RAW

ACS5_URL = "https://api.census.gov/data/2022/acs/acs5/subject"
ACS1_URL = "https://api.census.gov/data/2022/acs/acs1/subject"
VARS = ["S1701_C03_001E", "S1701_C03_001M", "S1701_C01_001E"]
PERCENT_VARS = ["S1701_C03_001E", "S1701_C03_001M"]

COUNTY_PARQUET = PROCESSED / "acs5_county_poverty.parquet"
STATE_PARQUET = PROCESSED / "acs1_state_poverty.parquet"

# Census annotation sentinels are large negative numbers (-222222222,
# -555555555, -666666666, -888888888, -999999999, and .5 variants).
_JAM_THRESHOLD = -1e8


def _api_key() -> str | None:
    """CENSUS_API_KEY from the environment, else the agent-secret keychain."""
    key = os.environ.get("CENSUS_API_KEY")
    if key:
        return key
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
    return None


def _download_json(url: str, params: dict, dest: Path, min_rows: int) -> Path:
    """Download an API response to dest; skip if a valid copy already exists."""
    if dest.exists():
        try:
            rows = json.loads(dest.read_text())
            if isinstance(rows, list) and len(rows) >= min_rows:
                return dest
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass  # corrupt partial download -> refetch
    resp = requests.get(url, params=params, timeout=120)
    resp.raise_for_status()
    rows = resp.json()
    if not isinstance(rows, list) or len(rows) < min_rows:
        raise RuntimeError(f"Unexpected response from {url}: {str(rows)[:200]}")
    dest.write_text(json.dumps(rows))
    return dest


def fetch(raw_dir: Path | None = None) -> dict[str, Path]:
    """Download ACS API responses and variable metadata into data/raw/acs/."""
    raw_dir = Path(raw_dir or RAW / "acs")
    raw_dir.mkdir(parents=True, exist_ok=True)
    params: dict[str, str] = {"get": "NAME," + ",".join(VARS)}
    key = _api_key()
    if key:
        params = {**params, "key": key}
    paths = {
        "acs5_county": _download_json(
            ACS5_URL,
            {**params, "for": "county:*"},
            raw_dir / "acs5_2022_s1701_county.json",
            min_rows=3000,
        ),
        "acs1_state": _download_json(
            ACS1_URL,
            {**params, "for": "state:*"},
            raw_dir / "acs1_2022_s1701_state.json",
            min_rows=40,
        ),
    }
    # Variable metadata, kept alongside the data as documentation (no key).
    for dataset, base in [("acs5", ACS5_URL), ("acs1", ACS1_URL)]:
        for var in VARS:
            dest = raw_dir / f"{dataset}_variable_{var}.json"
            if dest.exists() and dest.stat().st_size > 100:
                continue
            resp = requests.get(f"{base}/variables/{var}.json", timeout=60)
            resp.raise_for_status()
            dest.write_text(resp.text)
    return paths


def _frame(rows: list[list]) -> pd.DataFrame:
    """API response ([header, *rows]) -> DataFrame with cleaned numerics."""
    df = pd.DataFrame(rows[1:], columns=rows[0])
    for var in VARS:
        df[var] = pd.to_numeric(df[var], errors="coerce")
        df.loc[df[var] <= _JAM_THRESHOLD, var] = np.nan
    for var in PERCENT_VARS:  # negative percents are annotations, not data
        df.loc[df[var] < 0, var] = np.nan
    return df


def build(raw_dir: Path | None = None) -> tuple[Path, Path]:
    paths = fetch(raw_dir)
    meta = pd.read_parquet(COUNTIES_META_PARQUET)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    # County: 2018-2022 5-year, one row per universe geoid (NaN if missing).
    county = _frame(json.loads(paths["acs5_county"].read_text()))
    county["geoid"] = county["state"].str.zfill(2) + county["county"].str.zfill(3)
    county = county.drop_duplicates(subset="geoid")
    county_out = meta[["geoid"]].merge(
        county[["geoid", *VARS]], on="geoid", how="left", validate="1:1"
    )
    county_out["acs5_rate"] = county_out["S1701_C03_001E"] / 100.0
    county_out["acs5_moe90"] = county_out["S1701_C03_001M"] / 100.0
    county_out["acs5_universe"] = county_out["S1701_C01_001E"]
    county_out = county_out[["geoid", "acs5_rate", "acs5_moe90", "acs5_universe"]]
    county_out.to_parquet(COUNTY_PARQUET, index=False)

    # State: 2022 1-year, one row per state in the county universe (48 + DC).
    state = _frame(json.loads(paths["acs1_state"].read_text()))
    state["state_fips"] = state["state"].str.zfill(2)
    state = state.drop_duplicates(subset="state_fips")
    universe_states = meta[["state_fips"]].drop_duplicates().sort_values("state_fips")
    state_out = universe_states.merge(
        state[["state_fips", *VARS]], on="state_fips", how="left", validate="1:1"
    )
    state_out["acs1_rate"] = state_out["S1701_C03_001E"] / 100.0
    state_out["acs1_moe90"] = state_out["S1701_C03_001M"] / 100.0
    state_out["acs1_universe"] = state_out["S1701_C01_001E"]
    state_out = state_out[["state_fips", "acs1_rate", "acs1_moe90", "acs1_universe"]]
    state_out = state_out.reset_index(drop=True)
    state_out.to_parquet(STATE_PARQUET, index=False)

    return COUNTY_PARQUET, STATE_PARQUET


if __name__ == "__main__":
    county_path, state_path = build()
    county = pd.read_parquet(county_path)
    state = pd.read_parquet(state_path)
    print(
        f"acs: {county.acs5_rate.notna().sum()}/{len(county)} county rates -> "
        f"{county_path.name}; {state.acs1_rate.notna().sum()}/{len(state)} "
        f"state rates -> {state_path.name}"
    )
