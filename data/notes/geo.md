# geo — county boundaries (Census cartographic, 2022)

**Feature files:** `data/processed/counties.parquet`, `counties_meta.parquet`

- **Product:** US Census Bureau cartographic boundary files, counties,
  2022 vintage, 1:500,000 generalization (cb_2022_us_county_500k).
- **URL:** https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html
  (download handled by `src/povmap/data/geo.py`).
- **License:** US federal public-domain data (17 U.S.C. § 105).
- **Caveats:** 500k generalization trims coastline detail, so zonal
  statistics near shorelines lose a small number of edge pixels relative
  to full-resolution TIGER/Line polygons; the same polygons are used for
  every raster source, so features stay internally consistent. Universe is
  the cb_2022 lower-48 + DC county set (3,109 areas), which includes the
  9 Connecticut planning regions.
