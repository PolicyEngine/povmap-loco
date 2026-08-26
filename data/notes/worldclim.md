# worldclim — county temperature normals (annual mean, seasonal range)

## Output

`data/processed/features_climate.parquet` — 3,109 rows (one per lower-48 + DC
county), columns `geoid`, `tavg_annual_mean`, `tavg_seasonal_range` (both
degrees C). Built by `src/povmap/data/worldclim.py`.

## Source

- **Dataset**: WorldClim version 2.1 monthly average temperature (`tavg`)
  normals, 2.5-arc-minute (~4.6 km) global grid; 12 GeoTIFFs, one per month
  (January is 1, December is 12), units degrees C.
- **URL**: https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_tavg.zip
  (443,224,846 bytes; single zip containing `wc2.1_2.5m_tavg_01.tif` …
  `_12.tif`).
- **Vintage**: 1970–2000 climatology; WorldClim 2.1 released January 2020
  (per https://www.worldclim.org/data/worldclim21.html, read 2026-08-25).
  Note this is a 30-year climate *normal*, not a ~2020–2022 observation — used
  as a slow-moving climate feature, matching the benchmark paper's use of
  WorldClim.
- **License** (https://www.worldclim.org/about.html, read 2026-08-25): free
  for academic and other non-commercial use; redistribution or commercial use
  requires prior permission. This repo is non-commercial research use; the
  raw rasters stay in gitignored `data/raw/` and are not redistributed —
  only county-level zonal statistics ship in `data/processed/`.

## Processing

1. `fetch()`: stream the zip into `data/raw/worldclim/` (skipped when the 12
   extracted tifs are already present; the zip download is verified against
   the advertised byte size before extraction), extract all 12 GeoTIFFs.
2. Verify each GeoTIFF opens with rasterio and has global-grid dimensions
   before any zonal step.
3. Per-county monthly mean via the shared `povmap.zonal.county_zonal` helper
   (counties reprojected to the raster CRS — WGS84 lon/lat — nodata from the
   raster profile, default cell-selection rule: cell centers inside the
   polygon).
4. **Tiny-county gap fill**: counties smaller than a 2.5-arc-minute cell can
   get no cells under the default rule. For exactly the counties with any
   missing month, rerun zonal with `all_touched=True` and fill only those
   rows. In the 2026-08-25 build this affected exactly one county: 51678
   Lexington city, VA (an independent city of ~7 km²); it was filled, leaving
   0 missing counties.
5. Seasonal means: DJF = mean(Dec, Jan, Feb), MAM = mean(Mar, Apr, May),
   JJA = mean(Jun, Jul, Aug), SON = mean(Sep, Oct, Nov) — unweighted means of
   the three monthly county means (no day-count weighting). All rasters are
   1970–2000 normals, so DJF has no year-boundary issue.
6. `tavg_annual_mean` = unweighted mean of the four seasonal means;
   `tavg_seasonal_range` = max(seasonal means) − min(seasonal means)
   (hottest-season mean minus coldest-season mean).
7. Left-join onto `data/processed/counties_meta.parquet` so the parquet has
   exactly one row for every one of the 3,109 geoids.

Built values (2026-08-25 build): `tavg_annual_mean` spans −0.3 C (Lake and
San Juan counties, CO high Rockies) to 24.3 C (Monroe County, FL);
`tavg_seasonal_range` spans 5.7 C (San Francisco, CA — maritime) to 33.1 C
(Kittson County, MN, northern Red River Valley); 0 missing counties.

## Caveats

- 2.5-arc-minute resolution (~4.6 km at the equator; finer east–west spacing
  at US latitudes) is coarse relative to the smallest county-equivalents;
  the one gap-filled independent city (51678 Lexington, VA) averages
  boundary-touching cells, so its value leans on surrounding-area climate.
- Seasonal and annual means weight months equally, not by days in month.
- Coastal counties average only land cells (ocean is nodata in WorldClim).
- The 1970–2000 normal understates current (~2020s) temperatures by roughly
  the warming since the normal period; fine for a cross-sectional feature,
  wrong if read as current climate.
