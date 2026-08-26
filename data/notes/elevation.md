# elevation — WorldClim 2.1 30-arcsec elevation

## Output

`data/processed/features_elevation.parquet` — 3,109 rows (full county
universe), columns `geoid`, `elev_mean`, `elev_min`, `elev_max` (meters).
0 missing counties.

## Source (Plan A, used)

- URL: https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_elev.zip
  (338,188,707-byte zip containing `wc2.1_30s_elev.tif`, downloaded
  2026-08-25).
- Product: WorldClim 2.1 (released January 2020) elevation at 30 arc-seconds
  (~1 km), derived from SRTM by the WorldClim team
  (https://www.worldclim.org/data/worldclim21.html). Single global GeoTIFF,
  EPSG:4326, 43200×21600, int16 meters, nodata −32768.
- License: WorldClim 2.1 data are freely available for academic and other
  non-commercial use (worldclim.org licensing page). This repo is
  non-commercial research; the raw raster stays out of the repo, and only
  county-level zonal statistics (mean/min/max meters) are published in
  `data/processed/`.
- Plan B (not needed): GMTED2010 30-arcsec mean grid from USGS.

## Processing

1. `fetch()`: stream-download the zip to `data/raw/elevation/` (idempotent —
   skips when the zip matches the server byte size or the extracted GeoTIFF
   already opens in rasterio; verifies size against Content-Length), extract
   the GeoTIFF, and open it with rasterio before use.
2. `build()`: `povmap.zonal.county_zonal` with stats `mean`, `min`, `max` and
   prefix `elev_` — counties reprojected to the raster CRS (no-op: both are
   EPSG:4326), nodata from the raster profile (−32768), `all_touched=False`
   (cell counted when its center falls inside the county).
3. Left-join onto the `counties_meta.parquet` geoid universe; write parquet
   with columns ordered `geoid`, `elev_mean`, `elev_min`, `elev_max`.

Rebuild: `uv run python -m povmap.data.elevation`

## Sanity checks (2026-08-25 build)

- Lake County, CO (08065): mean 3,337 m (all high Rockies).
- Inyo County, CA (06027): min −84 m (Death Valley; Badwater is −86 m).
- Max county-max 4,276 m (Sierra Nevada; Mt Whitney is 4,421 m — a ~1 km
  cell average sits below the summit).
- Coastal counties near 0 (Monroe FL mean 4.6 m, Virginia Beach 6.3 m).
- `elev_min ≤ elev_mean ≤ elev_max` for all 3,109 counties; no NaNs.

## Caveats

- ~1 km cells smooth extremes: county `elev_max` understates true peak
  elevations and `elev_min` can miss the very lowest spots.
- Small coastal `elev_min` values of −1 to −7 m appear in low-lying coastal
  counties — SRTM-derived noise near sea level, left as-is.
- Values are int16 meters in the raster; stats are float64 after averaging.
