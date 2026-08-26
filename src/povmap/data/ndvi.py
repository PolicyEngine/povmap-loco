"""County NDVI seasonality from NASA NEO monthly MOD13 composites, 2022.

Source files: https://neo.gsfc.nasa.gov/archive/geotiff.float/MOD_NDVI_M/
The archive now serves natively named monthly files
(``MOD13C2.A2022DDD.061.<production>.tif``); the older
``MOD_NDVI_M_2022-MM.FLOAT.TIFF`` naming is gone.

IMPORTANT georeferencing fix: the served GeoTIFFs are the standard NEO
global 0.1-degree grid (1800 x 3600) but carry a wrong embedded transform
(0.05-degree pixels covering only 90N-0, 180W-0). Verified empirically by
probing known locations under both interpretations (Amazon 0.80, Sahara
0.12, London 0.70, central Australia finite, equatorial Atlantic NaN —
all correct only under the global 0.1-degree reading). ``build()`` writes
corrected copies with the proper global transform before zonal stats.

Nodata in these files is NaN (not the legacy NEO 99999 float sentinel);
values >= 99990 or outside [-1, 1] are masked defensively anyway.
"""

from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.transform import from_origin

from povmap.paths import PROCESSED, RAW, load_counties
from povmap.zonal import county_zonal

LISTING_URL = "https://neo.gsfc.nasa.gov/archive/geotiff.float/MOD_NDVI_M/"
YEAR = 2022
OUT_PARQUET = PROCESSED / "features_ndvi.parquet"

# Calendar-year seasons: DJF = Jan + Feb + Dec of 2022 (not Dec 2021) —
# documented in data/notes/ndvi.md.
SEASONS = {
    "djf": (1, 2, 12),
    "mam": (3, 4, 5),
    "jja": (6, 7, 8),
    "son": (9, 10, 11),
}

EXPECTED_SHAPE = (1800, 3600)  # NEO global 0.1-degree grid
GLOBAL_TRANSFORM = from_origin(-180.0, 90.0, 0.1, 0.1)
SENTINEL_MIN = 99990.0  # legacy NEO FLOAT nodata sentinel, masked defensively

_FNAME_RE = re.compile(rf"MOD13C2\.A{YEAR}(\d{{3}})\.061\.\d+\.tif")


def _month_of_doy(doy: int) -> int:
    return (_dt.date(YEAR, 1, 1) + _dt.timedelta(days=doy - 1)).month


def _local_files(raw_dir: Path) -> dict[int, Path]:
    """Map month -> already-downloaded raw file (complete files only)."""
    out: dict[int, Path] = {}
    for p in sorted(raw_dir.glob(f"MOD13C2.A{YEAR}*.061.*.tif")):
        m = _FNAME_RE.fullmatch(p.name)
        if m and p.stat().st_size > 1_000_000:
            out[_month_of_doy(int(m.group(1)))] = p
    return out


def fetch(raw_dir: Path | None = None) -> dict[int, Path]:
    """Download the 12 monthly 2022 NDVI GeoTIFFs from NASA NEO (idempotent).

    Returns {month: path}. Skips files already present and > 1 MB. Production
    timestamps in the filenames are not predictable, so missing months are
    discovered from the archive directory listing.
    """
    raw_dir = Path(raw_dir or RAW / "ndvi")
    raw_dir.mkdir(parents=True, exist_ok=True)
    have = _local_files(raw_dir)
    if len(have) == 12:
        return have

    resp = requests.get(LISTING_URL, timeout=120)
    resp.raise_for_status()
    listed = {
        _month_of_doy(int(m.group(1))): m.group(0)
        for m in _FNAME_RE.finditer(resp.text)
    }
    missing = sorted(set(listed) - set(have))
    for month in missing:
        fname = listed[month]
        dest = raw_dir / fname
        with requests.get(LISTING_URL + fname, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                f.writelines(r.iter_content(chunk_size=1 << 20))
    have = _local_files(raw_dir)
    if len(have) != 12:
        raise RuntimeError(
            f"expected 12 monthly files for {YEAR}, have months {sorted(have)}"
        )
    return have


def _fixed_raster(raw_path: Path, fixed_dir: Path) -> Path:
    """Write a copy with the correct global 0.1-degree transform (idempotent).

    Also masks legacy sentinels / out-of-range values to NaN. See module
    docstring for the evidence that the served transform is wrong.
    """
    fixed_dir.mkdir(parents=True, exist_ok=True)
    dest = fixed_dir / raw_path.name
    if dest.exists():
        try:
            with rasterio.open(dest) as src:
                if (
                    src.transform == GLOBAL_TRANSFORM
                    and (src.height, src.width) == EXPECTED_SHAPE
                ):
                    return dest
        except rasterio.errors.RasterioIOError:
            pass  # stale/corrupt: rewrite below
    with rasterio.open(raw_path) as src:
        if (src.height, src.width) != EXPECTED_SHAPE:
            raise ValueError(
                f"{raw_path.name}: unexpected shape {(src.height, src.width)}; "
                "the global-grid transform fix no longer applies"
            )
        a = src.read(1).astype("float32")
    a[(a >= SENTINEL_MIN) | (np.abs(a) > 1.0)] = np.nan
    profile = {
        "driver": "GTiff",
        "height": EXPECTED_SHAPE[0],
        "width": EXPECTED_SHAPE[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": GLOBAL_TRANSFORM,
        "nodata": np.nan,
        "compress": "deflate",
    }
    with rasterio.open(dest, "w", **profile) as dst:
        dst.write(a, 1)
    return dest


def build(raw_dir: Path | None = None) -> Path:
    """Monthly county means -> seasonal means -> annual/peak/trough/amplitude."""
    raw_dir = Path(raw_dir or RAW / "ndvi")
    files = fetch(raw_dir)
    fixed_dir = raw_dir / "fixed"
    counties = load_counties(with_geometry=True)

    monthly = counties[["geoid"]].copy()
    for month in sorted(files):
        fixed = _fixed_raster(files[month], fixed_dir)
        zs = county_zonal(
            fixed,
            stats=("mean",),
            prefix=f"m{month:02d}_",
            all_touched=True,
            counties=counties,
        )
        monthly = monthly.merge(zs, on="geoid", how="left")

    # Seasonal means over available months (skipna), then annual = mean of
    # the four seasonal means; peak/trough/amplitude across seasons.
    seasonal = monthly[["geoid"]].copy()
    for season, months in SEASONS.items():
        cols = [f"m{m:02d}_mean" for m in months]
        seasonal[season] = monthly[cols].mean(axis=1)
    season_cols = list(SEASONS)
    seasonal["ndvi_annual_avg"] = seasonal[season_cols].mean(axis=1)
    seasonal["ndvi_peak"] = seasonal[season_cols].max(axis=1)
    seasonal["ndvi_trough"] = seasonal[season_cols].min(axis=1)
    seasonal["ndvi_amplitude"] = seasonal["ndvi_peak"] - seasonal["ndvi_trough"]

    meta = load_counties(with_geometry=False)[["geoid"]]
    out = meta.merge(
        seasonal[
            ["geoid", "ndvi_annual_avg", "ndvi_peak", "ndvi_trough", "ndvi_amplitude"]
        ],
        on="geoid",
        how="left",
    )
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    path = build()
    df = pd.read_parquet(path)
    n_missing = int(df["ndvi_annual_avg"].isna().sum())
    print(
        f"{len(df)} counties, {n_missing} missing annual avg, "
        f"annual range [{df.ndvi_annual_avg.min():.3f}, "
        f"{df.ndvi_annual_avg.max():.3f}] -> {path}"
    )
