"""County universe: Census cartographic boundaries, lower 48 + DC."""

from pathlib import Path

import geopandas as gpd
import requests

from povmap.paths import (
    COUNTIES_META_PARQUET,
    COUNTIES_PARQUET,
    EXCLUDED_STATE_FIPS,
    PROCESSED,
    RAW,
)

URL = "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_county_500k.zip"


def fetch(raw_dir: Path | None = None) -> Path:
    raw_dir = Path(raw_dir or RAW / "geo")
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "cb_2022_us_county_500k.zip"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    resp = requests.get(URL, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def build(raw_dir: Path | None = None) -> Path:
    zip_path = fetch(raw_dir)
    gdf = gpd.read_file(f"zip://{zip_path}")
    gdf = gdf.rename(
        columns={"GEOID": "geoid", "STATEFP": "state_fips", "NAME": "name", "ALAND": "aland"}
    )
    gdf = gdf[~gdf["state_fips"].isin(EXCLUDED_STATE_FIPS)]
    gdf = gdf[["geoid", "state_fips", "name", "aland", "geometry"]].sort_values("geoid")
    gdf = gdf.reset_index(drop=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(COUNTIES_PARQUET)
    gdf.drop(columns="geometry").to_parquet(COUNTIES_META_PARQUET)
    return COUNTIES_PARQUET


if __name__ == "__main__":
    path = build()
    gdf = gpd.read_parquet(path)
    print(f"{len(gdf)} counties, {gdf.state_fips.nunique()} states -> {path}")
