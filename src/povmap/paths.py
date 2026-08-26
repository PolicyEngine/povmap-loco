"""Canonical repo paths and the county/state universe."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW = REPO_ROOT / "data" / "raw"
PROCESSED = REPO_ROOT / "data" / "processed"
NOTES = REPO_ROOT / "data" / "notes"
RESULTS = REPO_ROOT / "results"

# Lower 48 + DC. Excluded: Alaska (02, outside CHIRPS coverage), Hawaii (15),
# territories (60, 66, 69, 72, 78). DC (11) has a single county-equivalent, so
# it is never a held-out fold but stays in the training pool.
EXCLUDED_STATE_FIPS = {"02", "15", "60", "66", "69", "72", "78"}

COUNTIES_PARQUET = PROCESSED / "counties.parquet"  # GeoParquet with geometry
COUNTIES_META_PARQUET = PROCESSED / "counties_meta.parquet"  # no geometry


def load_counties(with_geometry: bool = True):
    """Load the county universe (lower 48 + DC), GEOID as 5-char string."""
    if with_geometry:
        import geopandas as gpd

        return gpd.read_parquet(COUNTIES_PARQUET)
    import pandas as pd

    return pd.read_parquet(COUNTIES_META_PARQUET)
