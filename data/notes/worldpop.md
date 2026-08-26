# population — WorldPop USA 2020 1km (worldpop.py)

## Source

- File used: `https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2020/USA/usa_ppp_2020_1km_Aggregated.tif`
  (52,715,668 bytes, downloaded 2026-08-25).
- Dataset record (verified via the WorldPop REST API,
  `https://www.worldpop.org/rest/data/pop/wpic1km?iso3=USA`, and the hub page
  `https://hub.worldpop.org/geodata/summary?id=29755`):
  - Title: "The spatial distribution of population in 2020 United States"
  - Category: Population Counts / Unconstrained individual countries
    2000-2020 (1km resolution) — the **non**-UN-adjusted variant (UN-adjusted
    files carry a `_UNadj` suffix and live in a separate category).
  - Units (per the record's own description): "Estimated total number of
    people per grid-cell" / "number of people per pixel", so county `pop_sum`
    is a county population total.
  - Resolution/CRS: 30 arc-seconds (~1km at the equator), WGS84 (EPSG:4326).
  - Method (per record): Random Forest-based dasymetric redistribution
    (top-down, unconstrained), aggregated from the 100m product.
  - DOI: 10.5258/SOTON/WP00670. Released 2020-06-22. Vintage: 2020.
- License: CC BY 4.0 (`https://hub.worldpop.org/data/licence.txt`).
- Citation from the record: WorldPop (School of Geography and Environmental
  Science, University of Southampton; Department of Geography and
  Geosciences, University of Louisville; Departement de Geographie,
  Universite de Namur) and CIESIN, Columbia University (2018). Global High
  Resolution Population Denominators Project. https://dx.doi.org/10.5258/SOTON/WP00670

This is Plan A from DESIGN.md; the GHS-POP fallback was not needed.

## Processing

1. `fetch()`: stream-download the GeoTIFF to
   `data/raw/population/usa_ppp_2020_1km_Aggregated.tif` (idempotent: kept if
   present and > 45MB; written via a `.part` temp file so partials never count
   as complete).
2. `build()`: verify rasterio opens the file, then `povmap.zonal.county_zonal`
   with stats (sum, mean, min, max), prefix `pop_`, band 1, default
   `all_touched=False` (a cell counts toward the county containing its
   center, so each cell is assigned to at most one county and sums are not
   double-counted). Counties reprojected to the raster CRS (no-op: both
   EPSG:4326); nodata (-99999) from the raster profile.
3. Left-join onto the 3,109-county universe (`counties_meta.parquet`) →
   `data/processed/features_population.parquet` with columns
   `geoid, pop_sum, pop_mean, pop_min, pop_max`.

## Results and checks

- 3,109 / 3,109 counties covered; 0 NaNs in any column; no negatives.
- Total `pop_sum` (lower 48 + DC): **340,514,096**.
- Los Angeles County (06037): 10,111,705 vs 2020 Census 10,014,009 (+1.0%).
- Top-5 counties by `pop_sum` (LA, Cook, Harris, Maricopa, San Diego) match
  the census ordering; smallest is Loving, TX (~100 vs census 64).
- Full-raster total (50 states + DC; the raster excludes PR/territories by
  its bounds): 343,475,956.

## Caveats

- **Runs high vs the 2020 Census**: full-raster 343.5M vs 331.4M census
  resident population (~+3.6%). WorldPop's unconstrained top-down totals are
  modeled national totals, not census counts; DESIGN.md deliberately uses
  WorldPop as *model-side* population (metrics-side truth uses SAIPE/Census).
  Do not mix these totals with census-based denominators.
- County sum (340.5M) < full-raster total (343.5M): the gap is Alaska +
  Hawaii (≈2.2M census) plus cells whose centers fall outside the 1:500k
  cartographic county polygons (coast/shoreline edges) under
  `all_touched=False`.
- `pop_min` is 0 for most counties (uninhabited cells); max observed cell
  value is ~43.6k people per ~1km cell (NYC), plausible for Manhattan-scale
  density.
- The 2020 grid predates the 2020 Census release (record date 2020-06-22);
  it is a projection-consistent estimate for 2020, not a census tabulation.
