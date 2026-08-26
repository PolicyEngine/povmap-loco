# Nighttime lights (features_nightlights.parquet)

## Source

**"The global NPP-VIIRS-like nighttime light data (Version 2) for 1992-2025"**
(Chen, Yu, et al.), Harvard Dataverse, doi:10.7910/DVN/YGIVCD, dataset
version 10.1. License: **CC0 1.0** (per the dataset's Dataverse metadata).

- Dataset JSON (native API, used to locate the file id):
  `https://dataverse.harvard.edu/api/datasets/:persistentId?persistentId=doi:10.7910/DVN/YGIVCD`
- File downloaded (no login required):
  `https://dataverse.harvard.edu/api/access/datafile/14085057`
  = `2022_Version2.zip` (92,838,438 bytes), containing
  `nppviirs_like_V2_2022.tif` (9,990,007,906 bytes uncompressed).
- Method paper for the underlying product (Version 1, 2000-2018): Chen, Z.,
  Yu, B., Yang, C., Zhou, Y., Yao, S., Qian, X., Wang, C., Wu, B., Wu, J.
  (2021), "An extended time series (2000-2018) of global NPP-VIIRS-like
  nighttime light data from a cross-sensor calibration", *Earth System
  Science Data* 13, 889-906, doi:10.5194/essd-13-889-2021. Version 2 extends
  the series to 1992-2025; for 2013+ (incl. our 2022 layer) the values come
  from corrected/desaturated real NPP-VIIRS monthly composites (median
  composite, background-noise removal, water mask), not simulation.

## Vintage

**2022** annual composite — chosen to match the SAIPE 2022 target vintage
(repo targets ~2020-2022).

## Substitution vs the benchmark paper

The paper uses NASA Black Marble **VNP46A4** (annual gap-filled VIIRS
radiance), which requires an Earthdata login/token. This repo substitutes the
login-free Chen et al. NPP-VIIRS-like Version 2 annual composite (plan A in
the data contract). Both are annual ~500 m VIIRS radiance composites in
nW/cm^2/sr; the substitute differs in compositing (median of corrected
monthly composites vs Black Marble's BRDF-corrected gap-filled retrieval).
Empirical check: New York County mean = 54.9 nW/cm^2/sr, in the range
reported for Manhattan in VNP46A4-class products. Fallbacks (not needed):
Li et al. harmonized DMSP-VIIRS (figshare 9828827, DN 0-63, saturates);
EOG VIIRS annual V2 (account-gated, no credential found).

## Raster properties (verified with rasterio)

- CRS EPSG:4326; global grid 80,150 x 31,083 px; resolution 0.0044916 deg
  (~500 m); dtype float32; nodata = -3.4028235e38; units nW/cm^2/sr.
- Water pixels are **0** (the product multiplies a water mask into the
  composite — see the embedded ESRI lineage XML), so coastal/riverine
  counties include zero-valued water pixels in their means (Black Marble
  zonal means share this property). Background (unlit land) is also ~0.

## Processing steps (src/povmap/data/nightlights.py)

1. `fetch()`: download the zip from the Dataverse access API (skip when the
   on-disk size equals the API-reported 92,838,438 bytes).
2. Extract `nppviirs_like_V2_2022.tif`; window-crop to the lower-48 + DC
   county bounds + 0.1 deg buffer with rasterio (`from_bounds`), write
   deflate-compressed `data/raw/nightlights/nppviirs_like_V2_2022_conus.tif`.
3. `build()`: `povmap.zonal.county_zonal` (counties reprojected to the raster
   CRS; nodata from the raster profile; cell-center inclusion, i.e.
   `all_touched=False`) -> mean/min/max/sum per county, prefixed `ntl_`;
   left-join onto the 3,109-county universe; write
   `data/processed/features_nightlights.parquet`.

## Result / QA

- 3,109 rows, **0 missing** on all four columns.
- ntl_mean: min 0.0004, median 0.36, mean 1.75, max 77.7. Top counties:
  DC, St. Louis city, Hudson NJ, Baltimore city, New York County — dense
  urban cores. Bottom: Petroleum MT, Catron NM, Hinsdale CO — near-empty
  rural counties. New York County (54.9) >> Loving County TX (4.2; nonzero
  from Permian Basin oil/gas flaring — a known real feature of NTL data,
  not noise).
- ntl_min is 0 for most counties (any unlit or water pixel); all values
  non-negative.

## Caveats

- Simple pixel stats on a geographic (unprojected) grid: `ntl_sum` counts
  pixels of slightly varying ground area (cos-latitude) and is a feature,
  not a physical radiance total.
- Compositing differences vs VNP46A4 mean absolute levels are not
  identical to the paper's input; rankings/contrasts (what the models use
  after standardization) are the meaningful content.
- 2022_Version2 supersedes the older `2022_HasMask_Version1` file also
  present in the dataset; we use Version 2 only.
