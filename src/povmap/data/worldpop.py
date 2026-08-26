"""Population features: WorldPop USA 2020 1km unconstrained top-down raster.

Source: WorldPop Global 2000-2020 1km aggregated people-per-pixel (ppp) series,
USA 2020 (https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2020/USA/).
Each cell value is the estimated number of people in that ~1km grid cell, so the
county `pop_sum` is a county population total. See data/notes/worldpop.md.
"""

from pathlib import Path

import pandas as pd
import rasterio
import requests

from povmap.paths import PROCESSED, RAW, load_counties
from povmap.zonal import county_zonal

URL = (
    "https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2020/USA/"
    "usa_ppp_2020_1km_Aggregated.tif"
)
# Full download is 52,715,668 bytes; anything much smaller is a broken partial.
MIN_COMPLETE_BYTES = 45_000_000
OUT_PARQUET = PROCESSED / "features_population.parquet"


def fetch(raw_dir: Path | None = None) -> Path:
    """Download the WorldPop raster (idempotent; resumes nothing, restarts)."""
    raw_dir = Path(raw_dir or RAW / "population")
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "usa_ppp_2020_1km_Aggregated.tif"
    if dest.exists() and dest.stat().st_size > MIN_COMPLETE_BYTES:
        return dest
    tmp = dest.with_suffix(".tif.part")
    with requests.get(URL, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            f.writelines(resp.iter_content(chunk_size=1 << 20))
    tmp.rename(dest)
    return dest


def build(raw_dir: Path | None = None) -> Path:
    """Zonal population stats per county -> features_population.parquet."""
    raster = fetch(raw_dir)
    # Sanity: rasterio must open the file before any zonal work.
    with rasterio.open(raster) as src:
        assert src.crs is not None, f"raster has no CRS: {raster}"
    stats = county_zonal(raster, stats=("sum", "mean", "min", "max"), prefix="pop_")
    meta = load_counties(with_geometry=False)
    out = meta[["geoid"]].merge(stats, on="geoid", how="left")
    out = out[["geoid", "pop_sum", "pop_mean", "pop_min", "pop_max"]]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    path = build()
    df = pd.read_parquet(path)
    n_missing = int(df["pop_sum"].isna().sum())
    print(
        f"{len(df)} counties, total pop {df['pop_sum'].sum():,.0f}, "
        f"{n_missing} missing -> {path}"
    )
