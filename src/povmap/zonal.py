"""Shared zonal-statistics helper: county summaries of a raster.

All feature agents use this so county handling is identical across sources.
"""

from pathlib import Path

import pandas as pd
import rasterio
from rasterstats import zonal_stats

from povmap.paths import load_counties


def county_zonal(
    raster_path: str | Path,
    stats: tuple[str, ...] = ("mean", "min", "max", "sum"),
    prefix: str = "",
    band: int = 1,
    all_touched: bool = False,
    counties=None,
) -> pd.DataFrame:
    """Compute per-county zonal stats for one raster band.

    Returns a DataFrame with `geoid` plus `{prefix}{stat}` columns. Counties
    are reprojected to the raster CRS. Nodata comes from the raster profile.
    """
    if counties is None:
        counties = load_counties(with_geometry=True)
    with rasterio.open(raster_path) as src:
        crs = src.crs
        nodata = src.nodata
    gdf = counties.to_crs(crs)
    zs = zonal_stats(
        gdf.geometry,
        str(raster_path),
        stats=list(stats),
        band=band,
        nodata=nodata,
        all_touched=all_touched,
    )
    out = pd.DataFrame(zs)
    out.columns = [f"{prefix}{c}" for c in out.columns]
    out.insert(0, "geoid", gdf["geoid"].values)
    return out
