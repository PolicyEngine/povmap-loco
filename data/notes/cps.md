# CPS ASEC 2023 households (income year 2022)

`data/processed/cps_households.parquet` — one row per interviewed CPS ASEC
2023 household in the lower 48 + DC (55,289 rows, 49 states). Built by
`src/povmap/data/cps.py`.

## Sources

- Data: <https://www2.census.gov/programs-surveys/cps/datasets/2023/march/asecpub23csv.zip>
  (150,165,063 bytes; contains `hhpub23.csv` 88,978 households,
  `pppub23.csv` 146,133 persons, `ffpub23.csv` 65,767 families — the family
  file is not used).
- Dictionary: <https://www2.census.gov/programs-surveys/cps/datasets/2023/march/asec2023_ddl_pub_full.pdf>
  ("ASEC 2023 Public Use Data Dictionary"). Every code below is quoted from
  this document.
- Vintage: 2023 ASEC supplement (collected Feb–Apr 2023); income and poverty
  reference year 2022. Files dated 2023-07-25 on census.gov.
- License: U.S. Census Bureau public-use data, public domain.

## Dictionary entries used (verified, household record)

- `H_SEQ` — "Household sequence number" (1:99999); unique in the file →
  `hh_id`.
- `H_HHTYPE` — "Type of household interview": 1 = Interview, 2 = Type A
  non-interview, 3 = Type B/C non-interview. Kept `H_HHTYPE = 1` only
  (56,839 of 88,978 records; non-interviews have zero weight and no person
  records).
- `GESTFIPS` — "State FIPS code", values 01–56 → zero-padded 2-char
  `state_fips`. Dropped AK (02) and HI (15) per the repo's lower-48+DC
  universe: 56,839 → 55,289 households.
- `HSUP_WGT` — "ASEC Supplement Final Weight", universe `H_HHTYPE = 1`,
  "2 implied decimals (example: 255212=2552.12)". The CSV stores the
  undivided integer, so `weight = HSUP_WGT / 100` (checked: national person
  totals only make sense after division). No nonpositive weights among
  interviewed households (dictionary flags no negative codes; verified 0 in
  data, so no special handling was needed).
- `H_TENURE` — "Tenure": 0 = Not in universe, 1 = Owned or being bought,
  2 = Rented, 3 = No cash rent; universe `H_HHTYPE = 1` →
  `own_home = (H_TENURE == 1)`.

## Dictionary entries used (verified, person record)

- `PH_SEQ` — "Household seq number", joins persons to `H_SEQ`.
- `POV_UNIV` — "POVERTY UNIVERSE FLAG": 0 = not in, 1 = in poverty universe
  (the 2023 public-use name for the OFFPOVUNIV concept). `u_cnt` = persons
  with `POV_UNIV = 1` in the household.
- `PERLIS` — "POVERTY LEVEL OF PERSONS (SUBFAMILY MEMBERS HAVE PRIMARY
  FAMILY RECODE)": -1 = not in poverty universe, 1 = BELOW POVERTY LEVEL,
  2 = 100–124%, 3 = 125–149%, 4 = 150%+ (the OFFPOV-style official-poverty
  recode in this file; there is no variable literally named OFFPOV).
  `p_cnt` = persons with `PERLIS = 1`. Verified `PERLIS = -1` ⇔
  `POV_UNIV = 0` (275 persons, e.g. unrelated individuals under 15).
- `u_cnt_517` / `p_cnt_517` — same two definitions restricted to
  `A_AGE` in 5–17.
- `A_AGE` — "Age": 00–79 = single years, 80 = 80–84, 85 = 85+ (topcoded).
- `A_EXPRRP` — "Expanded relationship code": 1 = Reference person with
  relatives, 2 = Reference person without relatives (3–14 = others; code 6
  unused). Householder = `A_EXPRRP ∈ {1, 2}`; exactly one per interviewed
  household (verified: 38,440 + 18,399 = 56,839).
- `A_MARITL` — "Marital status": 1 = Married - civilian spouse present,
  2 = Married - AF spouse present, 3 = spouse absent, 4 = widowed,
  5 = divorced, 6 = separated, 7 = never married. Spouse present =
  `A_MARITL ∈ {1, 2}`.
- `A_HGA` — "Educational attainment": 0 = Children, 31–38 = below HS
  diploma, 39 = High school graduate, 40 = Some college but no degree,
  41 = Associate degree (occupation/vocation), 42 = Associate degree
  (academic), 43 = Bachelor's, 44 = Master's, 45 = Professional school,
  46 = Doctorate. `head_educ_somecoll = A_HGA ∈ {40, 41, 42}`,
  `head_educ_ba = A_HGA ≥ 43`, HS-or-less (≤ 39) omitted.
- `A_LFSR` — "Labor force status recode": 0 = Children or Armed Forces,
  1 = Working, 2 = With job, not at work, 3 = Unemployed looking,
  4 = Unemployed on layoff, 7 = NILF.
  `head_employed = A_LFSR ∈ {1, 2}`.
- `PRDTRACE` — "Race": 01 = White only, 02 = Black only, … (26 codes).
  `head_black = (PRDTRACE == 2)`, i.e. Black alone.
- `PEHSPNON` — "Are you Spanish, Hispanic, or Latino?": 1 = Yes, 2 = No.
  `head_hisp = (PEHSPNON == 1)`.
- `PRDISFLG` — "Does this person have any of these disability conditions?":
  -1 = NIU, 1 = Yes, 2 = No; universe `PRPERTYP = 2` (adult civilian
  household members). `any_disab` = any household member with
  `PRDISFLG = 1`.

## Processing

1. Filter household file to `H_HHTYPE = 1`, drop AK/HI, zero-pad
   `GESTFIPS`.
2. Aggregate person file by `PH_SEQ`: household size, `u_cnt`, `p_cnt`,
   `u_cnt_517`, `p_cnt_517`, `n_child` (`A_AGE < 18`), `n_elderly`
   (`A_AGE ≥ 65`), `any_disab`.
3. Take householder rows (`A_EXPRRP ∈ {1, 2}`) for `head_*` columns;
   `single_parent` = householder with no spouse present
   (`A_MARITL ∉ {1, 2}`) and `n_child > 0`.
4. Join, `weight = HSUP_WGT / 100`, `log_hh_size = ln(household size)`,
   write parquet.

## Validation (against published figures)

- Person-weighted (MARSUPWT/100) national official poverty rate from the
  raw person file: 11.49% vs published 11.5% for 2022 (Census P60-280).
- From the built table (household-weighted person counts, lower 48 + DC):
  poverty rate 11.48%, universe total 316.2M persons, 5–17 rate 14.7%.
- Minimum households per state: 449 (Maine).

## Caveats

- **Household weights, not person weights**: the table carries `HSUP_WGT`
  (householder-level supplement weight). Person-count aggregates weighted by
  it differ slightly from MARSUPWT person-weighted totals (universe 316.2M
  household-weighted vs 327.9M person-weighted for the lower 48 + DC);
  rates barely move (11.48% vs 11.51%).
- **5–17 columns approximate SAIPE's concept**: `u_cnt_517`/`p_cnt_517`
  cover *all* persons aged 5–17 in the official poverty universe. SAIPE's
  "related children 5–17" instead counts children related to the family
  reference person (excluding married householders'/spouses' own status
  edge cases and unrelated children such as foster children). Our variant is
  slightly broader; treat comparisons with SAIPE 5–17 counts as approximate.
- **Armed-forces householders** get `head_employed = 0` (`A_LFSR = 0`
  covers children and armed forces jointly).
- **Disability** is only measured for adult civilians (`PRPERTYP = 2`);
  households whose only disabled member would be a child or an
  armed-forces member show `any_disab = 0`.
- `head_age` is topcoded (80 = 80–84, 85 = 85+).
- `A_AGE` 80/85 grouping makes `n_elderly` exact (threshold 65 < 80) but
  ages within 80+ indistinct.
- State FIPS is the *residence* state; CPS ASEC is state-representative but
  small-state samples (min 449 households) carry large sampling error —
  the point of the downstream exercise, not a defect.
