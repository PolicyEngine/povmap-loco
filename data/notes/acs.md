# acs — ACS S1701 poverty rates (county 5-year, state 1-year)

## Outputs

- `data/processed/acs5_county_poverty.parquet` — 3,109 rows (one per county
  in the lower-48 + DC universe): `geoid`, `acs5_rate`, `acs5_moe90`,
  `acs5_universe`. ACS 2018–2022 5-year.
- `data/processed/acs1_state_poverty.parquet` — 49 rows (48 lower-48 states
  + DC): `state_fips`, `acs1_rate`, `acs1_moe90`, `acs1_universe`.
  ACS 2022 1-year.

## Source

Census Bureau ACS subject table **S1701** ("Poverty Status in the Past 12
Months") via the Census Data API, vintage 2022:

- County (5-year):
  `https://api.census.gov/data/2022/acs/acs5/subject?get=NAME,S1701_C03_001E,S1701_C03_001M,S1701_C01_001E&for=county:*`
- State (1-year):
  `https://api.census.gov/data/2022/acs/acs1/subject?get=NAME,S1701_C03_001E,S1701_C03_001M,S1701_C01_001E&for=state:*`

Both requests were made with a `&key=` parameter (`CENSUS_API_KEY` from the
environment or the agent-secret keychain); the key is not stored in the repo.
Raw responses are cached in `data/raw/acs/` (gitignored):
`acs5_2022_s1701_county.json`, `acs1_2022_s1701_state.json`.

## Variables

Labels verified against the API's own variable metadata
(`https://api.census.gov/data/2022/acs/acs5/subject/variables/<VAR>.json`,
same for `acs1`; copies saved as `data/raw/acs/{acs5,acs1}_variable_*.json`):

| variable | label (from API metadata) | output column |
|---|---|---|
| `S1701_C03_001E` | Estimate!!Percent below poverty level!!Population for whom poverty status is determined | `acs5_rate` / `acs1_rate` (÷100 → fraction) |
| `S1701_C03_001M` | Margin of Error!!Percent below poverty level!!Population for whom poverty status is determined | `acs5_moe90` / `acs1_moe90` (÷100 → fraction) |
| `S1701_C01_001E` | Estimate!!Total!!Population for whom poverty status is determined | `acs5_universe` / `acs1_universe` (persons) |

ACS published margins of error are at the **90 percent confidence level**
(Census ACS documentation, "Instructions for Applying Statistical Testing").

## Processing

1. `fetch()` downloads the two API responses plus the six variable-metadata
   JSONs into `data/raw/acs/`; idempotent (skips files that already parse
   with the expected row counts).
2. Numeric parsing with `pd.to_numeric(errors="coerce")`; Census "jam"
   annotation sentinels (large negatives such as -555555555, -666666666) and
   any negative percent are set to NaN.
3. Percents divided by 100 to fractions.
4. County frame left-joined onto `data/processed/counties_meta.parquet`
   (3,109 geoids, `geoid` = `state`+`county` codes); state frame left-joined
   onto the 49 distinct `state_fips` in the same universe. Exactly one row
   per geoid / state_fips, NaN where the API has no value.

## Vintage

- County: ACS 2018–2022 5-year estimates (API vintage 2022), pulled
  2026-08-25.
- State: ACS 2022 1-year estimates (API vintage 2022), pulled 2026-08-25.

## License

US Census Bureau public data — public domain (17 U.S.C. § 105). API terms:
https://www.census.gov/data/developers/about/terms-of-service.html

## Coverage and caveats

- **No missing county values**: all 3,109 counties have rate, MOE, and
  universe in the 5-year file. Connecticut appears as its 9 planning regions
  (geoids 09110–09190) in the 2022-vintage ACS geography — verified in the
  API response — matching `cb_2022_us_county_500k`, so the join is clean.
- All 49 states (lower 48 + DC) have 1-year values — no suppression even for
  small states (WY, VT, ND...).
- Sanity ranges observed: county rates 0.016–0.558 (max = Oglala Lakota
  County, SD), county MOEs 0.002–0.192 (max = Kenedy County, TX, universe
  216), min county universe 96 (Loving County, TX); state rates 0.072–0.191.
- **Leakage discipline** (CLAUDE.md): the county file is validation-only for
  a held-out state. The 1-year state file is one of the two allowed
  inference-time survey margins for a held-out state.
- The 1-year state MOEs are much tighter (≤ 0.016) than county 5-year MOEs,
  as expected for state-level 1-year samples.
