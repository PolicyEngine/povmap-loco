# SAIPE 2022 — county and state poverty estimates

## Source

Census Bureau Small Area Income and Poverty Estimates (SAIPE), 2022 vintage
(released December 2023), via the timeseries API:

- Endpoint: `https://api.census.gov/data/timeseries/poverty/saipe`
- County query: `get=SAEPOVRTALL_PT,SAEPOVRTALL_LB90,SAEPOVRTALL_UB90,SAEPOVRT5_17R_PT,SAEPOVU_ALL&for=county:*&time=2022`
- State query: `get=SAEPOVRTALL_PT,SAEPOVRTALL_LB90,SAEPOVRTALL_UB90,SAEPOVU_ALL&for=state:*&time=2022`
- Variable definitions verified against
  `https://api.census.gov/data/timeseries/poverty/saipe/variables.json`
  (fetched 2026-08-25):
  - `SAEPOVRTALL_PT` — "All ages in Poverty, Rate Estimate" (percent)
  - `SAEPOVRTALL_LB90` / `SAEPOVRTALL_UB90` — 90% CI lower/upper bounds
  - `SAEPOVRT5_17R_PT` — "Ages 5-17 in Families in Poverty, Rate Estimate"
    (related children 5-17; percent)
  - `SAEPOVU_ALL` — "All Ages in Poverty Universe" (person count)
- API key: `CENSUS_API_KEY` from env (falls back to `agent-secret get
  CENSUS_API_KEY`, then keyless — Census allows low-volume keyless queries).
- Fallback (not needed; API succeeded): flat files under
  `https://www2.census.gov/programs-surveys/saipe/datasets/2022/2022-state-and-county/`.

License: US Census Bureau public-domain data (17 USC 105).

## Processing (`src/povmap/data/saipe.py`)

1. `fetch()` saves the two raw API responses to `data/raw/saipe/*.json`;
   idempotent (skips when the saved JSON parses and has the expected header).
2. `build()` converts percent rates to fractions (÷100), builds `geoid` =
   `state`+`county`, left-joins county stats onto the 3,109-row
   `counties_meta.parquet` universe, and writes:
   - `data/processed/saipe_county_2022.parquet`: `geoid`, `pov_rate_all`,
     `pov_rate_all_lb90`, `pov_rate_all_ub90`, `pov_rate_517`,
     `pov_universe_all` (Int64 count) — exactly 3,109 rows, no missing values.
   - `data/processed/saipe_state_2022.parquet`: `state_fips`, `pov_rate_all`,
     `pov_rate_all_lb90`, `pov_rate_all_ub90`, `pov_universe_all` — 51 rows
     (50 states + DC; AK/HI kept, filter to the lower-48+DC universe
     downstream).

## Checks (2026-08-25 build)

- API returned 3,144 county rows; the 35 not in our universe are exactly the
  AK (30) + HI (5) county-equivalents. Zero universe geoids missing.
- Connecticut: both SAIPE 2022 and the cb_2022 county universe use the nine
  planning regions (09110–09190), so the join is exact.
- County all-ages rate range 0.031–0.424; related-5-17 rate 0.021–0.552.
- Population-weighted (by `pov_universe_all`) national all-ages rate over the
  3,109 counties: 0.1260, matching the published US SAIPE 2022 rate of 12.6%.

## Caveats

- Rates are model-based estimates (not direct survey tabulations); CI bounds
  are the published 90% interval endpoints, converted to fractions.
- `pov_rate_517` is the "related children ages 5-17 in families" concept —
  the standard SAIPE school-age measure — not all children 5-17.
- `pov_universe_all` is the poverty universe (excludes e.g. institutionalized
  group quarters), so it is slightly below total resident population.
- **Leakage discipline:** county SAIPE values are validation targets only.
  For a held-out state they must never enter training, standardization,
  imputation, tuning, or raking; only the state-level margins in
  `saipe_state_2022.parquet` may be used at inference for held-out states.
