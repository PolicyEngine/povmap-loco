# cropland — percent cultivated crops per county (Annual NLCD 2021)

**Feature file:** `data/processed/features_cropland.parquet`
(`geoid`, `crop_mean`, `crop_sum`; one row per county, 3,109 rows)

- `crop_mean`: percent (0–100) of the county's classified NLCD pixels that
  are class 82 Cultivated Crops.
- `crop_sum`: cultivated-crops area in km² (class-82 pixel count × 900 m²).

## Source actually used (Plan C)

- **Product:** Annual NLCD Land Cover (LndCov), CONUS, year 2021,
  Collection 1.2, 30 m, EPSG:5070 (CONUS Albers).
- **URL:** https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_2021_CU_C1V2.zip
  (1,412,103,764 bytes; server Last-Modified 2026-04-20; downloaded
  2026-08-25 from the MRLC data portal, https://www.mrlc.gov/data).
- **Vintage:** land cover for calendar year 2021 (matches the repo's
  ~2020–2022 target; SAIPE labels are 2022).
- **License:** U.S. Geological Survey / MRLC public-domain federal data
  ("Data and Information distributed by MRLC are free for public use";
  https://www.mrlc.gov/data — no login, no key).
- **Documentation:** Annual NLCD Collection 1 Science Product User Guide
  (LSDS-2103), linked from https://www.mrlc.gov/data/project/annual-nlcd;
  class legend and definitions:
  https://www.mrlc.gov/sites/default/files/NLCDclasses.pdf

## Processing steps (`src/povmap/data/cropland.py`)

1. `fetch()`: stream-download the zip (idempotent: skipped when the full
   1.41 GB zip or extracted GeoTIFF is present), extract the single `.tif`,
   verify rasterio opens it.
2. `_cultivated_indicator()`: one pass over the CONUS raster in 2,048-row
   slabs writing a uint8 indicator GeoTIFF — 1 where the land-cover class is
   82 (Cultivated Crops), 0 for every other classified class, 255 (nodata)
   where the source is nodata (250 per the source profile / LSDS-2103).
   Written atomically (temp file renamed on completion) so a partial run
   never poses as complete.
3. `build()`: shared `povmap.zonal.county_zonal` helper on the indicator
   raster (counties reprojected to the raster CRS; default center-of-pixel
   inclusion, `all_touched=False`) with stats mean and sum. Zonal mean of
   the 0/1 indicator × 100 = percent cultivated crops; zonal sum × 900 m²
   = cultivated area in km². Left-joined onto
   `data/processed/counties_meta.parquet` geoids.

## Class definition and the pasture/hay exclusion

MRLC legend (NLCDclasses.pdf, same modified Anderson Level II legend used
by Annual NLCD):

- **82 Cultivated Crops:** "areas used for the production of annual crops,
  such as corn, soybeans, vegetables, tobacco, and cotton, and also
  perennial woody crops such as orchards and vineyards … includes all land
  being actively tilled."
- **81 Pasture/Hay** (excluded): "grasses, legumes, or grass-legume
  mixtures planted for livestock grazing or the production of seed or hay
  crops, typically on a perennial cycle."

Class 81 is excluded because it is perennial forage/grazing land, not
cultivated cropland; including it would blur cropping intensity with
ranching (e.g., much of the Great Plains and Appalachian valleys) and would
depart from the WorldCover "cropland" concept the paper uses, which is
annual cropland (see below).

## Substitution vs the benchmark paper (document in all writeups)

The paper builds **percent cropland from ESA WorldCover 10 m** (class 40
"Cropland": "land covered with annual cropland that is sowed/planted and
harvestable at least once within the 12 months after the sowing/planting
date" — WorldCover Product User Manual v2.0,
https://worldcover2021.esa.int/data/docs/WorldCover_PUM_V2.0.pdf). We
substitute **NLCD Cultivated Crops at 30 m**. Both are satellite-derived
land-cover crop shares. Known definitional differences:

- WorldCover class 40 covers **annual** cropland only (orchards/vineyards
  fall under tree cover); NLCD 82 **includes** perennial woody crops.
- Resolution 10 m vs 30 m; WorldCover is global (paper needs
  cross-country comparability), NLCD is US-specific and generally more
  accurate for CONUS.
- Neither includes pasture/hay.

WorldCover 2021 CONUS was rejected only for weight (~100 3°×3° tiles,
tens of GB) — documented substitution, same construct.

## Fall-through record (Plans A and B)

- **Plan A — EPA EnviroAtlas county land-cover CSV: not available.** The
  current EnviroAtlas national CSV bundle
  (https://enviroatlas.epa.gov/download/CONUS_metrics_CSV.zip, Aug 2025
  changelog, kept in `data/raw/cropland/`) contains `LandCover_CONUS.csv`
  keyed by `HUC_12` only — no county-keyed land-cover table remains in the
  distribution. The legacy county product ("EnviroAtlas — 2011 Land Cover
  … Proportions by County") was NLCD-2011 vintage (stale vs our 2021
  target) and its data.gov landing page now 404s.
- **Plan B — USDA NASS CDL county pixel counts: viable but inferior; kept
  as fallback.** `County_Pixel_Count.zip`
  (https://www.nass.usda.gov/Research_and_Science/Cropland/docs/County_Pixel_Count.zip,
  linked from the CDL FAQ,
  https://www.nass.usda.gov/Research_and_Science/Cropland/sarsfaqs2.php)
  contains `CDL_Cnty_Pixel_2021_30m.csv` with per-county pixel counts for
  every CDL category. Two problems: (1) its 2021 FIPS codes predate the
  Connecticut planning-region change, so the 9 CT geoids in our cb_2022
  universe (09110–09190) would all be NaN — exactly at the ≥3,100 coverage
  floor and degrading the CT fold; (2) "cultivated crops" would have to be
  assembled from ~100 CDL crop categories (plus fallow), an avoidable
  class-mapping judgment call. The zip is retained in `data/raw/cropland/`.

## Caveats

- Denominator for `crop_mean` = all *classified* pixels in the county
  (including open water); nodata pixels (outside the CONUS mapped area)
  are excluded by the shared zonal helper. This is "percent of mapped
  county area", closest to the paper's area-share features.
- Census cartographic 500k boundaries are generalized; sliver differences
  at 30 m are negligible for county-scale shares.
- Annual NLCD Collection 1.2 (June 2026 reprocessing) supersedes the
  legacy "NLCD 2021" release (nlcd_2021_land_cover_l48); we use the
  current collection. Values for 2021 differ trivially between C1V1 and
  C1V2 (file sizes differ by <600 bytes).
- Build results: 3,109 counties, zero missing values (all 9 CT planning
  regions covered with real zonal statistics, crop_mean 0.05–2.65%);
  national crop_mean min 0.00, max 91.02, mean 21.78 percent.
