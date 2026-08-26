"""WorldClim 2.1 county temperature normals: annual mean and seasonal range.

Source: WorldClim 2.1 monthly average-temperature normals (tavg, degrees C,
1970-2000 climatology, released January 2020), 2.5-arc-minute global grid,
distributed as one zip of 12 GeoTIFFs (January is 1, December is 12).
Docs: https://www.worldclim.org/data/worldclim21.html

Processing: per-county monthly means (zonal statistics) -> seasonal means
DJF/MAM/JJA/SON (unweighted mean of the three monthly normals) ->
  tavg_annual_mean    = mean of the four seasonal means
  tavg_seasonal_range = hottest-season mean minus coldest-season mean
"""

import zipfile
from pathlib import Path

import pandas as pd
import rasterio
import requests

from povmap.paths import PROCESSED, RAW, load_counties
from povmap.zonal import county_zonal

URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_tavg.zip"
ZIP_NAME = "wc2.1_2.5m_tavg.zip"
# Content-Length advertised by geodata.ucdavis.edu (checked 2026-08-25).
ZIP_SIZE = 443_224_846
MONTHS = range(1, 13)
# Meteorological seasons; all twelve rasters are 1970-2000 normals, so DJF
# simply averages the December, January, and February normal grids.
SEASONS = {
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}
OUT_PARQUET = PROCESSED / "features_climate.parquet"


def month_tif(raw_dir: Path, month: int) -> Path:
    return raw_dir / f"wc2.1_2.5m_tavg_{month:02d}.tif"


def _tifs_complete(raw_dir: Path) -> bool:
    # Each extracted monthly GeoTIFF is ~55-100 MB; anything tiny is a
    # truncated extraction.
    return all(
        month_tif(raw_dir, m).exists()
        and month_tif(raw_dir, m).stat().st_size > 10_000_000
        for m in MONTHS
    )


def fetch(raw_dir: Path | None = None) -> Path:
    """Download the WorldClim tavg zip and extract the 12 GeoTIFFs (idempotent)."""
    raw_dir = Path(raw_dir or RAW / "worldclim")
    raw_dir.mkdir(parents=True, exist_ok=True)
    if _tifs_complete(raw_dir):
        return raw_dir
    dest = raw_dir / ZIP_NAME
    if not (dest.exists() and dest.stat().st_size == ZIP_SIZE):
        with requests.get(URL, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as f:
                f.writelines(resp.iter_content(chunk_size=1 << 20))
        if dest.stat().st_size != ZIP_SIZE:
            raise RuntimeError(
                f"{dest} is {dest.stat().st_size} bytes, expected {ZIP_SIZE}"
            )
    with zipfile.ZipFile(dest) as zf:
        zf.extractall(raw_dir)
    if not _tifs_complete(raw_dir):
        raise RuntimeError(f"extraction into {raw_dir} did not yield 12 monthly tifs")
    return raw_dir


def _verify_raster(path: Path) -> None:
    """Confirm rasterio can open the file and it looks like the global grid."""
    with rasterio.open(path) as src:
        if src.count < 1 or src.width < 1000 or src.height < 1000:
            raise RuntimeError(f"{path} does not look like a global WorldClim grid")


def _monthly_county_means(raw_dir: Path, counties) -> pd.DataFrame:
    """geoid + m01_mean..m12_mean county means, gap-filling tiny counties.

    The primary pass uses the shared default (cells whose center falls inside
    the polygon). Counties smaller than a 2.5-arc-minute cell can then have no
    cells (in the 2026-08-25 build, exactly one: 51678 Lexington city, VA); a
    second pass with all_touched=True fills exactly those counties.
    """
    out = pd.DataFrame({"geoid": counties["geoid"].values})
    for m in MONTHS:
        tif = month_tif(raw_dir, m)
        _verify_raster(tif)
        df = county_zonal(tif, stats=("mean",), prefix=f"m{m:02d}_", counties=counties)
        out = out.merge(df, on="geoid", how="left", validate="1:1")
    month_cols = [f"m{m:02d}_mean" for m in MONTHS]
    missing = out[month_cols].isna().any(axis=1)
    if missing.any():
        sub = counties[counties["geoid"].isin(out.loc[missing, "geoid"])]
        fill = pd.DataFrame({"geoid": sub["geoid"].values})
        for m in MONTHS:
            df = county_zonal(
                month_tif(raw_dir, m),
                stats=("mean",),
                prefix=f"m{m:02d}_",
                counties=sub,
                all_touched=True,
            )
            fill = fill.merge(df, on="geoid", how="left", validate="1:1")
        out = out.set_index("geoid")
        out.update(fill.set_index("geoid"), overwrite=False)
        out = out.reset_index()
    return out


def build(raw_dir: Path | None = None) -> Path:
    raw_dir = fetch(raw_dir)
    counties = load_counties(with_geometry=True)
    monthly = _monthly_county_means(raw_dir, counties)
    # Seasonal means: NaN unless all three months are present (missingness is
    # grid-driven, so in practice months are all present or all absent).
    for season, months in SEASONS.items():
        cols = [f"m{m:02d}_mean" for m in months]
        monthly[f"tavg_{season}"] = monthly[cols].mean(axis=1, skipna=False)
    season_cols = [f"tavg_{s}" for s in SEASONS]
    monthly["tavg_annual_mean"] = monthly[season_cols].mean(axis=1, skipna=False)
    monthly["tavg_seasonal_range"] = monthly[season_cols].max(
        axis=1, skipna=False
    ) - monthly[season_cols].min(axis=1, skipna=False)
    meta = load_counties(with_geometry=False)
    out = meta[["geoid"]].merge(
        monthly[["geoid", "tavg_annual_mean", "tavg_seasonal_range"]],
        on="geoid",
        how="left",
        validate="1:1",
    )
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    path = build()
    df = pd.read_parquet(path)
    n_missing = int(df["tavg_annual_mean"].isna().sum())
    print(
        f"{len(df)} counties -> {path} | "
        f"annual mean {df.tavg_annual_mean.min():.1f}..{df.tavg_annual_mean.max():.1f} C, "
        f"seasonal range {df.tavg_seasonal_range.min():.1f}..{df.tavg_seasonal_range.max():.1f} C, "
        f"{n_missing} missing"
    )
