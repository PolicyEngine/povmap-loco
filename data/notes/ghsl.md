# builtup — GHSL GHS-BUILT-S R2023A (epoch 2020, 1 km)

Output: `data/processed/features_builtup.parquet` — `geoid`, `built_sum`,
`built_mean`, `built_min`, `built_max`. One row per county (3,109; zero
missing as of the 2026-08-25 build).

## Source

- Product: **GHS_BUILT_S_E2020_GLOBE_R2023A_54009_1000 V1-0** — GHS built-up
  surface grid, derived from Sentinel-2 composite and Landsat, epoch 2020,
  global mosaic, World Mollweide (ESRI:54009), 1000 m resolution.
- Exact URL used (verified and downloaded 2026-08-25):
  `https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2020_GLOBE_R2023A_54009_1000/V1-0/GHS_BUILT_S_E2020_GLOBE_R2023A_54009_1000_V1_0.zip`
  (152,527,564 bytes; contains the .tif, .tif.ovr overviews, and the
  GHSL Data Package 2023 report PDF).
- Vintage: epoch 2020 estimate from the multitemporal 1975–2030 series,
  release R2023A (tif dated 2023-04-13 in the zip).
- License: **CC BY 4.0** (per `copyright.txt` alongside the zip: (c) European
  Union, 1995–2026; Commission Decision 2011/833/EU reuse policy).
- Citation (from the bundled report, §2.1.7): Pesaresi, Martino; Politis,
  Panagiotis (2023): *GHS-BUILT-S R2023A - GHS built-up surface grid, derived
  from Sentinel2 composite and Landsat, multitemporal (1975-2030)*. European
  Commission, Joint Research Centre (JRC) [Dataset]
  doi:10.2905/9F06F36F-4B11-47EC-ABB0-4F8B7B1D72EA.

## Value semantics (verified against the bundled GHSL Data Package 2023 PDF, Table 12, §2.1.5)

- Encoding UInt32; unit **built square meters in the grid cell**; value range
  0–1,000,000 for the 1 km product (a fully built 1 km cell = 1e6 m²);
  NoData = 4294967295. Confirmed identical in the raster profile via rasterio
  (CRS ESRI:54009, 1000 m pixels, uint32, nodata 4294967295).

## Processing

1. `fetch()`: stream the zip into `data/raw/builtup/` (skips when the
   complete zip or extracted tif is already present, byte-size checked),
   extract the GeoTIFF.
2. `build()`: `povmap.zonal.county_zonal` — counties reprojected to
   ESRI:54009, per-county zonal `sum/mean/min/max` of band 1 with the
   raster's own nodata; stats left-joined onto
   `data/processed/counties_meta.parquet` so every one of the 3,109 geoids
   gets exactly one row.

## Checks / caveats

- 3,109/3,109 counties covered, no NaN, no negatives; `built_max` observed
  ≤ 613,837 (within the documented 1e6 cap); every county has positive
  `built_sum` (min 221,376 m²).
- Face validity: highest `built_mean` counties are Kings NY, San Francisco,
  Queens NY, Bronx NY, Philadelphia; New York County (36061) built_sum
  (1.8e7) ≫ Loving County TX (48301) (3.6e5).
- `built_sum` is total built-up surface m² per county from 1 km cells whose
  centers fall inside the (reprojected) county polygon (`all_touched=False`
  default); small coastal slivers may lose edge cells — acceptable at 1 km
  for county-scale features.
- The JRC report carries a disclaimer that reprojecting the Mollweide product
  needs care; we reproject the *county vectors* to the raster CRS instead of
  warping the raster, avoiding that issue.
- Epoch 2020 is a model estimate within a multitemporal series (2025/2030
  epochs are projections; 2020 is observation-based), matching the repo's
  ~2020–2022 vintage target.
