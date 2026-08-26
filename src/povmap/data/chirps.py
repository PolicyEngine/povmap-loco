"""Rainfall features: CHIRPS v2.0 annual precipitation, 5-year mean 2018-2022.

Source: UCSB Climate Hazards Center, global annual GeoTIFFs at 0.05 degrees,
https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/
Units are mm/year. The fill value is -9999 (oceans etc.), but the GeoTIFF
profile does NOT declare it (nodata tag is None) — verified by inspection:
pixel values of exactly -9999.0 cover the oceans. Build masks -9999 (and any
negative value; precipitation is nonnegative) explicitly and declares
nodata=-9999 on the derived climatology raster so the shared zonal helper,
which reads nodata from the profile, masks correctly. CHIRPS covers 50S-50N,
which contains the entire lower 48 + DC (the northernmost county reaches
~49.4N), so every county must get a value.

Aggregation choice (documented in data/notes/chirps.md): the five annual
rasters are averaged PIXEL-WISE into a single 2018-2022 climatology raster,
then one zonal pass computes county stats. rain_min/rain_max are therefore
the spatial min/max of the 5-year mean-annual-precipitation surface within
the county, not averages of single-year extremes.

Counties smaller than a 0.05-degree pixel (a handful of Virginia independent
cities) contain no pixel center; for those the zonal stats are re-run with
all_touched=True and filled in.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests

from povmap.paths import PROCESSED, RAW, load_counties
from povmap.zonal import county_zonal

YEARS = (2018, 2019, 2020, 2021, 2022)
URL_TMPL = (
    "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/"
    "chirps-v2.0.{year}.tif"
)
RAW_DIR = RAW / "rainfall"
# Server reports ~57.6 MB per annual tif; treat anything smaller as partial.
MIN_BYTES = 50_000_000
OUT_PARQUET = PROCESSED / "features_rainfall.parquet"


def _year_path(year: int, raw_dir: Path) -> Path:
    return raw_dir / f"chirps-v2.0.{year}.tif"


def _download(url: str, dest: Path, retries: int = 3) -> None:
    """Stream one file to dest with retries; remove partial file on failure."""
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(30, 300)) as resp:
                resp.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    f.writelines(resp.iter_content(chunk_size=1 << 20))
                tmp.rename(dest)
            return
        except Exception:
            if dest.exists():
                dest.unlink()
            part = dest.with_suffix(dest.suffix + ".part")
            if part.exists():
                part.unlink()
            if attempt == retries:
                raise


def fetch(raw_dir: Path | None = None) -> list[Path]:
    """Download the five annual tifs; skip files already complete."""
    raw_dir = Path(raw_dir or RAW_DIR)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for year in YEARS:
        dest = _year_path(year, raw_dir)
        if not (dest.exists() and dest.stat().st_size >= MIN_BYTES):
            _download(URL_TMPL.format(year=year), dest)
        # Verify the file is a readable raster before accepting it.
        with rasterio.open(dest):
            pass
        paths.append(dest)
    return paths


NODATA = -9999.0  # CHC fill value; NOT declared in the source tif profiles.


def _mean_raster(paths: list[Path], out_path: Path) -> Path:
    """Pixel-wise mean of the annual rasters, masking the -9999 fill value."""
    with rasterio.open(paths[0]) as src:
        profile = src.profile.copy()
        shape = (src.height, src.width)
        transform = src.transform
    total = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.int16)
    for p in paths:
        with rasterio.open(p) as src:
            if (src.height, src.width) != shape or src.transform != transform:
                raise ValueError(f"grid mismatch in {p.name}")
            arr = src.read(1)
        if not (arr == NODATA).any():
            raise ValueError(f"no -9999 fill pixels found in {p.name}; check source")
        # Precipitation is nonnegative; anything negative is fill.
        valid = np.isfinite(arr) & (arr >= 0)
        total[valid] += arr[valid].astype(np.float64)
        count += valid.astype(np.int16)
    mean = np.full(shape, NODATA, dtype=np.float32)
    has = count > 0
    mean[has] = (total[has] / count[has]).astype(np.float32)
    profile.update(dtype="float32", nodata=NODATA, compress="lzw")
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mean, 1)
    return out_path


def build(raw_dir: Path | None = None) -> Path:
    raw_dir = Path(raw_dir or RAW_DIR)
    paths = fetch(raw_dir)
    mean_tif = raw_dir / "chirps-v2.0.mean_2018_2022.tif"
    if not mean_tif.exists():
        _mean_raster(paths, mean_tif)

    counties = load_counties(with_geometry=True)
    stats = county_zonal(mean_tif, prefix="rain_", counties=counties)

    # Counties with no pixel center (smaller than one 0.05-degree cell):
    # redo with all_touched=True so every county gets a value.
    missing = stats["rain_mean"].isna()
    if missing.any():
        redo_geoids = stats.loc[missing, "geoid"]
        sub = counties[counties["geoid"].isin(redo_geoids)]
        fill = county_zonal(mean_tif, prefix="rain_", all_touched=True, counties=sub)
        stats = stats.set_index("geoid")
        fill = fill.set_index("geoid")
        stats.loc[fill.index] = fill
        stats = stats.reset_index()

    meta = load_counties(with_geometry=False)
    out = meta[["geoid"]].merge(stats, on="geoid", how="left")
    out = out[["geoid", "rain_mean", "rain_min", "rain_max", "rain_sum"]]

    assert len(out) == len(meta) == 3109, f"expected 3109 rows, got {len(out)}"
    n_nan = int(
        out[["rain_mean", "rain_min", "rain_max", "rain_sum"]].isna().sum().sum()
    )
    assert n_nan == 0, (
        f"{n_nan} NaN rainfall values; CHIRPS covers 50S-50N so all lower-48 "
        "counties must have values"
    )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    path = build()
    df = pd.read_parquet(path)
    print(
        f"{len(df)} counties -> {path} | rain_mean mm/yr: "
        f"min {df.rain_mean.min():.0f}, median {df.rain_mean.median():.0f}, "
        f"max {df.rain_mean.max():.0f}"
    )
