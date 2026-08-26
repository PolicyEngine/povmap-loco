"""Nighttime lights: county zonal stats from an annual 2022 composite.

Source (login-free analog of the paper's NASA Black Marble VNP46A4, which
requires an Earthdata login): "The global NPP-VIIRS-like nighttime light data
(Version 2) for 1992-2025" (Chen, Yu, et al.), Harvard Dataverse
doi:10.7910/DVN/YGIVCD, CC0 1.0. We use the 2022 annual composite
(file id 14085057, `2022_Version2.zip` -> `nppviirs_like_V2_2022.tif`),
a global ~500 m (0.00449 deg) EPSG:4326 float32 radiance grid in
nW/cm^2/sr. See data/notes/nightlights.md for details and the substitution
rationale.
"""

import zipfile
from pathlib import Path

import pandas as pd
import rasterio
import requests
from rasterio.windows import from_bounds

from povmap.paths import PROCESSED, RAW, load_counties
from povmap.zonal import county_zonal

YEAR = 2022
DATAFILE_ID = 14085057  # 2022_Version2.zip in doi:10.7910/DVN/YGIVCD (v10.1)
URL = f"https://dataverse.harvard.edu/api/access/datafile/{DATAFILE_ID}"
ZIP_NAME = "2022_Version2.zip"
ZIP_SIZE = 92_838_438  # bytes, from the dataset JSON (native API)
TIF_NAME = "nppviirs_like_V2_2022.tif"
TIF_SIZE = 9_990_007_906  # uncompressed global GeoTIFF, bytes
CONUS_TIF_NAME = "nppviirs_like_V2_2022_conus.tif"
CROP_BUFFER_DEG = 0.1

OUT_PARQUET = PROCESSED / "features_nightlights.parquet"
FEATURES = ["ntl_mean", "ntl_min", "ntl_max", "ntl_sum"]


def _raw_dir(raw_dir: Path | None = None) -> Path:
    d = Path(raw_dir or RAW / "nightlights")
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(raw_dir: Path | None = None) -> Path:
    """Download the 2022 zip from Harvard Dataverse (skip if complete)."""
    d = _raw_dir(raw_dir)
    dest = d / ZIP_NAME
    if dest.exists() and dest.stat().st_size == ZIP_SIZE:
        return dest
    tmp = dest.with_suffix(".zip.part")
    with requests.get(URL, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            f.writelines(resp.iter_content(chunk_size=1 << 20))
    if tmp.stat().st_size != ZIP_SIZE:
        raise RuntimeError(
            f"Downloaded {tmp.stat().st_size} bytes, expected {ZIP_SIZE}"
        )
    tmp.replace(dest)
    return dest


def _extract_global_tif(raw_dir: Path | None = None) -> Path:
    """Extract the global GeoTIFF from the zip (skip if already extracted)."""
    d = _raw_dir(raw_dir)
    tif = d / TIF_NAME
    if tif.exists() and tif.stat().st_size == TIF_SIZE:
        return tif
    zip_path = fetch(raw_dir)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(TIF_NAME, path=d)
    if tif.stat().st_size != TIF_SIZE:
        raise RuntimeError(f"Extracted {tif.stat().st_size} bytes, expected {TIF_SIZE}")
    return tif


def _crop_conus(raw_dir: Path | None = None, counties=None) -> Path:
    """Window-crop the global raster to lower-48 bounds (+buffer), deflate."""
    d = _raw_dir(raw_dir)
    conus = d / CONUS_TIF_NAME
    if conus.exists():
        try:
            with rasterio.open(conus) as src:
                if src.width > 0 and src.height > 0:
                    return conus
        except rasterio.errors.RasterioIOError:
            conus.unlink()
    if counties is None:
        counties = load_counties(with_geometry=True)
    global_tif = _extract_global_tif(raw_dir)
    with rasterio.open(global_tif) as src:
        west, south, east, north = counties.to_crs(src.crs).total_bounds
        window = (
            from_bounds(
                west - CROP_BUFFER_DEG,
                south - CROP_BUFFER_DEG,
                east + CROP_BUFFER_DEG,
                north + CROP_BUFFER_DEG,
                src.transform,
            )
            .round_offsets()
            .round_lengths()
        )
        data = src.read(1, window=window)
        profile = src.profile.copy()
        profile.update(
            width=data.shape[1],
            height=data.shape[0],
            transform=src.window_transform(window),
            compress="deflate",
            tiled=True,
        )
    tmp = conus.with_suffix(".tif.part")
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(data, 1)
    tmp.replace(conus)
    return conus


def build(raw_dir: Path | None = None) -> Path:
    counties = load_counties(with_geometry=True)
    conus_tif = _crop_conus(raw_dir, counties=counties)
    stats = county_zonal(conus_tif, prefix="ntl_", counties=counties)
    meta = load_counties(with_geometry=False)[["geoid"]]
    out = meta.merge(stats, on="geoid", how="left")
    out = out[["geoid", *FEATURES]]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    path = build()
    df = pd.read_parquet(path)
    n_missing = int(df["ntl_mean"].isna().sum())
    print(
        f"{len(df)} counties -> {path} | ntl_mean: mean="
        f"{df.ntl_mean.mean():.3f} min={df.ntl_mean.min():.4f} "
        f"max={df.ntl_mean.max():.2f} | missing={n_missing}"
    )
