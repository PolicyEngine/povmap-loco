# Rainfall: CHIRPS v2.0 annual precipitation (5-year mean 2018-2022)

**Output:** `data/processed/features_rainfall.parquet` — columns `geoid`,
`rain_mean`, `rain_min`, `rain_max`, `rain_sum`; one row per county (3,109),
no missing values. Units: mm/year (stats of the 5-year mean-annual surface).

## Source

- CHIRPS v2.0 (Climate Hazards group InfraRed Precipitation with Station
  data), UCSB Climate Hazards Center. Global annual GeoTIFFs, 0.05 deg
  (~5 km), EPSG:4326, 50S-50N.
- Exact URLs (downloaded 2026-08-25 by `povmap.data.chirps.fetch()` into
  `data/raw/rainfall/`, ~57.6 MB each):
  - https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.2018.tif
  - https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.2019.tif
  - https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.2020.tif
  - https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.2021.tif
  - https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.2022.tif
- Vintage: annual totals 2018-2022 (matches the ACS 5-year window and SAIPE
  2022 target vintage).
- License: CHIRPS is in the public domain / free to use (CHC distributes it
  openly at data.chc.ucsb.edu; see https://www.chc.ucsb.edu/data/chirps).
  Reference: Funk et al. (2015), "The climate hazards infrared precipitation
  with stations", Scientific Data 2, 150066.

## Processing

1. Download the five annual tifs (idempotent: files >= 50 MB are kept).
2. Pixel-wise mean across the five years into a single climatology raster
   (`data/raw/rainfall/chirps-v2.0.mean_2018_2022.tif`, float32, LZW).
   **Choice documented per DESIGN.md:** average rasters first, then one zonal
   pass — the features describe the county's 5-year mean-annual-precipitation
   surface, so `rain_min`/`rain_max` are the *spatial* extremes of the
   climatology within the county (stable against single-year anomalies), not
   averages of yearly extremes.
3. Zonal stats (mean/min/max/sum) per county via the shared
   `povmap.zonal.county_zonal` helper (counties reprojected to EPSG:4326;
   default center-based rasterization).
4. Counties smaller than one 0.05-deg cell get no pixel center; those are
   re-run with `all_touched=True` and filled. In this build that was 6
   Virginia independent cities: 51530 Buena Vista, 51580 Covington, 51595
   Emporia, 51600 Fairfax city, 51610 Falls Church, 51678 Lexington.
5. Left-join onto the 3,109-county universe; build asserts full coverage
   (CHIRPS reaches 50N; the northernmost lower-48 county is ~49.4N).

## Caveats

- **Nodata is NOT declared in the source GeoTIFF profiles** (nodata tag is
  None) even though ocean pixels are filled with -9999. The build masks
  `value < 0` (precipitation is nonnegative; only fill is negative), verifies
  -9999 fill pixels exist in each year, and writes `nodata=-9999` into the
  derived climatology raster's profile so the shared zonal helper masks
  correctly. Feeding the raw annual tifs straight to `county_zonal` would
  contaminate coastal counties with -9999s.
- `rain_sum` is the sum of pixel values over the county in geographic
  coordinates, so it scales with pixel count (area proxy distorted by the
  varying east-west extent of a 0.05-deg cell with latitude). Fine as a
  relative feature; not a physical water volume.
- 0.05 deg (~4-5.5 km) is coarse relative to the smallest county-equivalents
  (independent cities); their values are effectively the value of the cell(s)
  they touch.
- Sanity spot-checks against NOAA normals: Mobile AL 1,760 mm (~1,700
  expected), Clark NV 157 mm, El Paso TX 225 mm, DC 1,267 mm — all plausible.
  County `rain_mean` range 69-2,164 mm, median 1,116 mm.
