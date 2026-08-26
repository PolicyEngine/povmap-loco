"""Elevation features: WorldClim 2.1 30-arcsec elevation (SRTM-derived, ~1km).

Plan A (used): WorldClim 2.1 `wc2.1_30s_elev.zip` — a single global GeoTIFF
(EPSG:4326, 30 arc-second, int16 meters, nodata -32768) derived from SRTM.
Plan B (not needed): GMTED2010 30-arcsec mean grid from USGS.

Output: data/processed/features_elevation.parquet with columns
geoid, elev_mean, elev_min, elev_max — one row per county in the universe.
"""

import zipfile
from pathlib import Path

import pandas as pd
import rasterio
import requests

from povmap.paths import PROCESSED, RAW, load_counties
from povmap.zonal import county_zonal

URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_elev.zip"
ZIP_NAME = "wc2.1_30s_elev.zip"
TIF_NAME = "wc2.1_30s_elev.tif"
# Sizes observed 2026-08-25 (server Content-Length / extracted file).
ZIP_SIZE = 338_188_707
OUT_PARQUET = PROCESSED / "features_elevation.parquet"


def fetch(raw_dir: Path | None = None) -> Path:
    """Download and extract the WorldClim elevation GeoTIFF. Idempotent."""
    raw_dir = Path(raw_dir or RAW / "elevation")
    raw_dir.mkdir(parents=True, exist_ok=True)
    tif_path = raw_dir / TIF_NAME
    if tif_path.exists() and tif_path.stat().st_size > 100_000_000:
        with rasterio.open(tif_path):  # verify it is a readable raster
            pass
        return tif_path

    zip_path = raw_dir / ZIP_NAME
    if not (zip_path.exists() and zip_path.stat().st_size == ZIP_SIZE):
        part = zip_path.with_suffix(".zip.part")
        with requests.get(URL, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            expected = int(resp.headers.get("Content-Length", 0))
            with open(part, "wb") as f:
                f.writelines(resp.iter_content(chunk_size=1 << 20))
        got = part.stat().st_size
        if expected and got != expected:
            raise OSError(f"incomplete download: {got} of {expected} bytes")
        part.rename(zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(TIF_NAME, raw_dir)
    with rasterio.open(tif_path):  # verify before use
        pass
    return tif_path


def build(raw_dir: Path | None = None) -> Path:
    """Zonal elevation stats per county -> features_elevation.parquet."""
    tif_path = fetch(raw_dir)
    stats = county_zonal(tif_path, stats=("mean", "min", "max"), prefix="elev_")
    meta = load_counties(with_geometry=False)
    out = meta[["geoid"]].merge(stats, on="geoid", how="left")
    out = out[["geoid", "elev_mean", "elev_min", "elev_max"]]
    assert len(out) == len(meta), "row count must match county universe"
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    path = build()
    df = pd.read_parquet(path)
    n_missing = int(df["elev_mean"].isna().sum())
    print(
        f"{len(df)} counties, elev_mean [{df.elev_mean.min():.0f}, "
        f"{df.elev_mean.max():.0f}] m, {n_missing} missing -> {path}"
    )
