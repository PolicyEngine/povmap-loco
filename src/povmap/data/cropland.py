"""County percent cultivated crops from Annual NLCD (MRLC) land cover, 2021.

Plan history (details + citations in data/notes/cropland.md):

- Plan A (EPA EnviroAtlas county land-cover CSV): the current EnviroAtlas
  CONUS distribution (Aug 2025) ships land cover by 12-digit HUC only
  (LandCover_CONUS.csv has no county key); the old county-level land-cover
  product was NLCD-2011 vintage and its data.gov entry is gone. Not usable.
- Plan B (USDA NASS Cropland Data Layer county pixel counts,
  County_Pixel_Count.zip): downloadable and kept in data/raw/cropland/, but
  the 2021 file is keyed to pre-2022 county FIPS, so all 9 Connecticut
  planning regions in our cb_2022 universe would be missing, and mapping
  ~100 CDL crop categories onto NLCD "cultivated crops" adds a class-mapping
  judgment call. Held as fallback only.
- Plan C (USED): Annual NLCD Land Cover, CONUS 30 m, year 2021, Collection
  1.2 (MRLC direct download). Class 82 = Cultivated Crops; class 81
  Pasture/Hay is excluded (perennial grass/legume forage is not cultivated
  cropland in the NLCD legend). Zonal stats run against the repo's own
  cb_2022 county polygons via the shared `county_zonal` helper, so all
  3,109 counties (incl. CT planning regions) are covered.

Substitution note: the benchmark paper uses ESA WorldCover percent cropland;
this feature substitutes NLCD cultivated crops (both satellite-derived land
cover). See data/notes/cropland.md for the definitional differences.

Outputs `data/processed/features_cropland.parquet` with columns:
- geoid: 5-char county FIPS (3,109 rows, one per county)
- crop_mean: percent of the county's classified NLCD pixels that are
  Cultivated Crops (class 82), 0-100
- crop_sum: cultivated-crops area in km^2 (30 m pixel count x 900 m^2)
"""

import zipfile
from pathlib import Path

import rasterio
import requests

from povmap.paths import PROCESSED, RAW, load_counties
from povmap.zonal import county_zonal

URL = (
    "https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/"
    "Annual_NLCD_LndCov_2021_CU_C1V2.zip"
)
RAW_DIR = RAW / "cropland"
ZIP_PATH = RAW_DIR / "Annual_NLCD_LndCov_2021_CU_C1V2.zip"
TIF_NAME = "Annual_NLCD_LndCov_2021_CU_C1V2.tif"
# content-length advertised by mrlc.gov on 2026-08-25
ZIP_BYTES = 1_412_103_764

# Annual NLCD land-cover legend (MRLC): 82 = Cultivated Crops. 81 Pasture/Hay
# deliberately excluded — see module docstring and data/notes/cropland.md.
CULTIVATED_CROPS_CLASS = 82
PIXEL_AREA_KM2 = 30.0 * 30.0 / 1e6

OUT_PARQUET = PROCESSED / "features_cropland.parquet"


def fetch() -> Path:
    """Download and extract the Annual NLCD 2021 CONUS land-cover GeoTIFF.

    Idempotent: skips the download when the complete zip is present and the
    extraction when the GeoTIFF is present.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tif = RAW_DIR / TIF_NAME
    if tif.exists() and tif.stat().st_size > 1_000_000_000:
        return tif
    if not (ZIP_PATH.exists() and ZIP_PATH.stat().st_size >= ZIP_BYTES):
        part = ZIP_PATH.with_name(ZIP_PATH.name + ".part")
        with requests.get(URL, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(part, "wb") as f:
                f.writelines(resp.iter_content(1 << 22))
        part.rename(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        tifs = [n for n in zf.namelist() if n.lower().endswith(".tif")]
        if len(tifs) != 1:
            raise RuntimeError(f"expected one .tif in {ZIP_PATH.name}, got {tifs}")
        member = tifs[0]
        with zf.open(member) as src, open(tif, "wb") as dst:
            while True:
                chunk = src.read(1 << 22)
                if not chunk:
                    break
                dst.write(chunk)
    # Verify rasterio can open it before any zonal work.
    with rasterio.open(tif) as src:
        assert src.count == 1 and src.crs is not None
    return tif


def _cultivated_indicator(tif: Path) -> Path:
    """Write a uint8 raster: 1 = Cultivated Crops (82), 0 = other classified
    land cover, 255 (nodata) = unclassified/outside CONUS.

    The shared `county_zonal` helper then gives crop fraction as the plain
    zonal mean, keeping county handling identical to the other raster
    sources. Idempotent: the output only exists once fully written.
    """
    out = RAW_DIR / "cultivated_crops_indicator_2021.tif"
    if out.exists():
        return out
    tmp = out.with_name(out.name + ".part.tif")
    with rasterio.open(tif) as src:
        nodata_src = src.nodata
        if nodata_src is None:
            # Annual NLCD Collection 1 land cover uses 250 as nodata (LSDS-2103
            # science product user guide); only used if the profile lacks it.
            nodata_src = 250
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="uint8",
            count=1,
            nodata=255,
            compress="deflate",
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER",
        )
        rows_per_chunk = 2048
        with rasterio.open(tmp, "w", **profile) as dst:
            for row0 in range(0, src.height, rows_per_chunk):
                nrows = min(rows_per_chunk, src.height - row0)
                window = rasterio.windows.Window(0, row0, src.width, nrows)
                a = src.read(1, window=window)
                ind = (a == CULTIVATED_CROPS_CLASS).astype("uint8")
                ind[a == nodata_src] = 255
                dst.write(ind, 1, window=window)
                print(
                    f"indicator rows {row0 + nrows}/{src.height}",
                    flush=True,
                )
    tmp.rename(out)
    return out


def build() -> Path:
    tif = fetch()
    indicator = _cultivated_indicator(tif)
    stats = county_zonal(indicator, stats=("mean", "sum"), prefix="crop_")
    # Mean of the 0/1 indicator over valid pixels -> percent 0-100.
    stats["crop_mean"] = stats["crop_mean"] * 100.0
    # Sum of the indicator = cultivated-crop pixel count -> km^2.
    stats["crop_sum"] = stats["crop_sum"] * PIXEL_AREA_KM2
    meta = load_counties(with_geometry=False)
    out = meta[["geoid"]].merge(stats, on="geoid", how="left")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    import pandas as pd

    path = build()
    df = pd.read_parquet(path)
    ia = df[df.geoid.str.startswith("19")].crop_mean.mean()
    nv = df[df.geoid.str.startswith("32")].crop_mean.mean()
    print(
        f"{len(df)} counties, crop_mean non-null {df.crop_mean.notna().sum()}, "
        f"IA mean {ia:.1f}% vs NV mean {nv:.1f}% -> {path}"
    )
