"""County built-up surface: GHSL GHS-BUILT-S R2023A, epoch 2020, 1 km global.

Values are built-up surface in m2 per 1 km grid cell (uint32, 0-1,000,000,
nodata 4294967295), World Mollweide (ESRI:54009). Verified against the
GHSL Data Package 2023 report (Table 12) shipped inside the download zip.
"""

import zipfile
from pathlib import Path

import rasterio
import requests

from povmap.paths import PROCESSED, RAW, load_counties
from povmap.zonal import county_zonal

BASE_URL = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
    "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2020_GLOBE_R2023A_54009_1000/V1-0/"
)
ZIP_NAME = "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_1000_V1_0.zip"
TIF_NAME = "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_1000_V1_0.tif"
ZIP_BYTES = 152_527_564  # server size, checked 2026-08-25
TIF_BYTES = 100_445_297  # uncompressed size from the zip index
OUT_PARQUET = PROCESSED / "features_builtup.parquet"
STATS = ("sum", "mean", "min", "max")
COLUMNS = ["geoid", "built_sum", "built_mean", "built_min", "built_max"]


def fetch(raw_dir: Path | None = None) -> Path:
    """Download and extract the global 1 km mosaic; skip complete files."""
    raw_dir = Path(raw_dir or RAW / "builtup")
    raw_dir.mkdir(parents=True, exist_ok=True)
    tif = raw_dir / TIF_NAME
    if tif.exists() and tif.stat().st_size == TIF_BYTES:
        return tif
    zip_path = raw_dir / ZIP_NAME
    if not (zip_path.exists() and zip_path.stat().st_size == ZIP_BYTES):
        part = zip_path.with_suffix(".zip.part")
        with requests.get(BASE_URL + ZIP_NAME, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(part, "wb") as f:
                f.writelines(resp.iter_content(chunk_size=1 << 20))
        part.rename(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(TIF_NAME, raw_dir)
    return tif


def build(raw_dir: Path | None = None) -> Path:
    """Zonal county stats of built-up surface -> features_builtup.parquet."""
    tif = fetch(raw_dir)
    with rasterio.open(tif) as src:  # fail fast on a corrupt download
        assert src.crs is not None and src.count == 1
    stats = county_zonal(tif, stats=STATS, prefix="built_")
    meta = load_counties(with_geometry=False)
    out = meta[["geoid"]].merge(stats, on="geoid", how="left")[COLUMNS]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    import pandas as pd

    path = build()
    df = pd.read_parquet(path)
    n_missing = int(df["built_sum"].isna().sum())
    print(
        f"{len(df)} counties, {n_missing} missing, "
        f"built_mean range [{df.built_mean.min():.0f}, {df.built_mean.max():.0f}] "
        f"m2/km2 cell -> {path}"
    )
