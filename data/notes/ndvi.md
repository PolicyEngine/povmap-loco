# ndvi — county NDVI seasonality (2022)

## Output

`data/processed/features_ndvi.parquet`: `geoid`, `ndvi_annual_avg`,
`ndvi_peak`, `ndvi_trough`, `ndvi_amplitude`. 3,109 rows (full county
universe); 3,107 covered.

## Source

NASA NEO (NASA Earth Observations) monthly vegetation-index archive,
float GeoTIFF branch. Directory (verified 2026-08-25):

- Listing: https://neo.gsfc.nasa.gov/archive/geotiff.float/MOD_NDVI_M/

The naming anticipated at planning time
(`MOD_NDVI_M_2022-MM.FLOAT.TIFF`) **no longer exists**; the archive now
serves natively named MODIS Terra monthly CMG composites
(MOD13C2, Collection 6.1 — Didan, K., MODIS/Terra Vegetation Indices
Monthly L3 Global CMG, NASA LP DAAC). Exact files used (12 months of
2022; `A2022DDD` = start day-of-year, non-leap):

```
MOD13C2.A2022001.061.2022035060912.tif   # Jan
MOD13C2.A2022032.061.2022066011432.tif   # Feb
MOD13C2.A2022060.061.2022108194209.tif   # Mar
MOD13C2.A2022091.061.2022136120313.tif   # Apr
MOD13C2.A2022121.061.2022168105355.tif   # May
MOD13C2.A2022152.061.2022201123617.tif   # Jun
MOD13C2.A2022182.061.2022232164108.tif   # Jul
MOD13C2.A2022213.061.2022258145129.tif   # Aug
MOD13C2.A2022244.061.2022297185735.tif   # Sep
MOD13C2.A2022274.061.2022307143218.tif   # Oct
MOD13C2.A2022305.061.2022351055011.tif   # Nov
MOD13C2.A2022335.061.2023006093823.tif   # Dec
```

Each ~6 MB, float32, single band, NaN nodata. Production timestamps in
the names are not predictable, so `fetch()` discovers filenames from the
directory listing (idempotent: months already on disk are skipped).

**Vintage:** calendar year 2022 (matches SAIPE 2022).

**License:** NASA data are free and open (no restrictions on use or
redistribution); NEO asks for acknowledgment of "NASA Earth
Observations" and the underlying MODIS science team. Cite MOD13C2 v061
(NASA LP DAAC).

## Georeferencing fix (important)

The served GeoTIFFs carry a **wrong embedded transform**: 0.05-degree
pixels spanning only 90N–0, 180W–0 (the NW quadrant). The data are in
fact the standard NEO **global 0.1-degree grid** (1800 x 3600,
-180..180, 90..-90). Verified empirically by probing the array under
both interpretations: under global-0.1, Amazon = 0.80, Sahara = 0.12,
London = 0.70, central Australia finite, equatorial Atlantic = NaN —
all physically correct; under the embedded quadrant reading those pixels
land in nonsensical places. Also, the southern half of the array has the
low land fraction (9% valid) the real southern hemisphere has. `build()`
therefore writes corrected copies (`data/raw/ndvi/fixed/`) with
transform `from_origin(-180, 90, 0.1, 0.1)`, CRS EPSG:4326, NaN nodata,
before any zonal statistics. If NASA later fixes the files, the
shape check in `_fixed_raster` (expects 1800 x 3600) guards against the
fix being applied to a different grid.

Nodata is NaN in all 12 files (value range [-0.2, 0.998]); the legacy
NEO float sentinel (99999) does not occur but is masked defensively
(`>= 99990` or |v| > 1 -> NaN).

## Processing

1. `fetch()`: download the 12 monthly files to `data/raw/ndvi/`.
2. Fix the transform (above) -> `data/raw/ndvi/fixed/`.
3. Per-county monthly mean NDVI via the shared `county_zonal` helper
   with `all_touched=True` (so small counties still get cells) and the
   raster's NaN nodata.
4. Seasonal means: **calendar-year seasons** — DJF = Jan + Feb + Dec
   *of 2022* (not Dec 2021), MAM, JJA, SON. Month means within a season
   are averaged with skip-NaN.
5. `ndvi_annual_avg` = mean of the four seasonal means; `ndvi_peak` =
   max seasonal mean; `ndvi_trough` = min; `ndvi_amplitude` = peak −
   trough.
6. Left-join onto the county universe -> exactly 3,109 rows.

## Caveats

- **Resolution:** 0.1 degree (~9 km at these latitudes) is much coarser
  than the MODIS 1-km products the benchmark paper uses. Small eastern
  counties average only a handful of cells (mitigated, not solved, by
  `all_touched=True`). The MOD13C2 native 0.05-degree CMG via Earthdata
  was the planned upgrade, but no Earthdata credentials were available,
  so per the plan we stayed with NEO.
- **Missing counties (2):** Dukes, MA (25007) and Nantucket, MA (25019)
  — island counties (Martha's Vineyard, Nantucket) whose 0.1-degree
  cells are ocean-masked NaN in every month. Left as NaN.
- Calendar-year DJF mixes the ends of one winter rather than one
  continuous winter; documented choice to keep the vintage strictly
  2022.
- MOD13C2 is Terra-only (MODIS Terra has known orbital-drift and band
  degradation late in its life; 2022 values are still within the
  science-quality record).
- Plausibility checks: VT counties 0.44–0.70 annual vs Clark NV 0.14;
  LA 0.30, Miami-Dade 0.48, Williams ND amplitude 0.53 (strong northern
  plains seasonality). Range across counties: annual [0.118, 0.818],
  trough >= -0.021, peak <= 0.892.
