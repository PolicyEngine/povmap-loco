# Design: leave-one-state-out microlevel poverty-map transfer

**Status: exploratory research prototype, published as-is; results and
caveats live in `results/WRITEUP.md`.**

## The question

The benchmark paper (see `NOTES/paper_notes.md`) transfers
P(area poverty rate | area remote-sensing features) across borders: fit on
other countries' SAE maps, predict the held-out country's map, anchor to one
national headcount. Its documented failure modes (preliminary-draft
numbers; they may move): dispersion compression
(ratio 0.65, Gini 0.14 vs 0.24), tail-rank collapse (tail-40 Spearman 0.205
vs full 0.651), and a level error the anchor must remove.

The idea tested here (Max Ghenis's): transfer **P(household composition | area
features)** instead — a spatial-allocation model that reweights the country's
own national survey microdata into areas, supervised on training areas so that
implied area poverty rates match the training maps. The held-out region's own
survey then supplies the full income distribution; satellites only decide
who-lives-where. Level error should vanish by construction (the state anchor
is a survey margin), and dispersion comes from the microdata joint
distribution rather than a conditional mean.

US prototype: states play countries, counties play areas, SAIPE plays the
official SAE maps, CPS ASEC plays the national household survey, the ACS
1-year state poverty rate plays the published national headcount.

## Information sets (keep these exactly matched)

Both methods, for held-out state s, may use ONLY:
1. County remote-sensing features x_c for all counties (incl. state s).
2. Training states' county poverty rates (SAIPE) as supervision labels.
3. State-level margins for s: ACS 1-year state poverty rate (the anchor) and
   county population from the gridded-population raster (WorldPop). No other
   state-s information.

The micro method additionally uses the **national CPS microdata pool** — that
is the point of the comparison: the survey exists in every real scenario and
the area-level approach leaves it unused. State this asymmetry explicitly in
all writeups.

**Never available for state s (validation only): SAIPE county values, ACS
5-year county values, anything county-resolved from surveys.**

## Fold structure

- Folds: 48 lower-48 states. DC is training-only (single county-equivalent).
- Panel averages reported two ways: all 48 folds, and a **core panel** of
  states with ≥ 25 counties (tail-40 and in-state references are degenerate
  for tiny-county states; disclose both).
- Per-fold discipline (mirrors paper Section 2.2): feature standardization
  means/SDs and imputation medians computed on training states only, frozen,
  applied to the held-out state. Hyperparameters tuned by inner LOCO over
  training states only. The |r|>0.80 correlation filter (with ntl_mean held
  out of it) is applied once on the full-sample feature matrix (X-only step,
  mirrors the paper's global filter; document as such).

## Estimators

### A. Area-level comparator (mirrors the paper)

1. **Beta multilevel** (`src/povmap/area_model.py`): y_c ~ Beta(μφ, (1−μ)φ),
   logit μ = x'β + u_s + v_s·ntl_mean, (u_s, v_s) ~ N(0, Σ). No boundary mass
   in US data, so this is the paper's ordered beta with the cutpoint machinery
   inactive (document). Fit by maximum marginal likelihood (torch,
   Gauss-Hermite integration over the random effects); fallback to
   intercept-only RE if the slope spec fails to converge (convergence checked
   explicitly — gradient, LBFGS status, guardrail-pinned scales; AM-02/03).
   **Weighting decision (AM-01):** the paper passes per-area 1/n_c weights to
   glmmTMB (per-observation log-likelihood multipliers). Fractional weights
   INSIDE a marginal-likelihood integrand are structurally biased toward zero
   random-effect variance and collapsed σ_u on synthetic recovery
   (tests/verify/AREA_MODEL_LOCO_FINDINGS.md). We therefore implement the
   equal-state-influence intent in the RE-safe form: counties enter each
   state's integrand unweighted; each state's marginal log-likelihood is then
   weighted by its mean per-county weight (= 1/n_s), so states influence
   (β, Σ, φ) equally while random effects stay identified. Documented
   deviation from the paper's literal weighting mechanics. Transfer prediction: fixed
   effects only, marginalize over (u, v) with 5,000 draws from N(0, Σ̂),
   ŷ = mean of F(η⁰ + u + v·ntl) — reproduce their compression mechanism
   faithfully.
2. **Random forest**: sklearn RandomForestRegressor, n_estimators=1000,
   max_features tuned over {4, 6, 10} by inner LOCO within the training pool,
   sample_weight = 1/n_s.
3. **Anchor**: logit shift δ via root-finding so the population-weighted mean
   over state-s counties equals the ACS 1-year state rate (population weights
   = WorldPop county totals — model-side population, not census). Clip
   predictions to [1e-4, 1−1e-4] before the logit.
4. **In-state reference**: same estimators refit within state s by 5-fold CV
   over counties (states with ≥ 25 counties), standardized on inner training
   folds — the paper's in-country reference.

### B. Microlevel allocation (the idea under test)

`src/povmap/micro_model.py`. Pool: CPS ASEC households h with national weight
d_h, person counts (poverty-universe persons u_h, poor persons p_h), and a
composition vector z_h of **demographics only — no income, no poverty
status**: log household size, n children (<18), n elderly (65+), householder
age (standardized), householder education (3 dummies: HS-or-less omitted,
some college, BA+), householder employed, single-parent flag, householder
Black, householder Hispanic, own home, any-disability flag. (Exact list may be
tuned; the no-income rule is hard.)

- **Tilt model**: county log-tilt t_c = W x̃_c + b (linear map from the ~20
  standardized features to R^dim(z)); household weight in county c:
  w_ch ∝ d_h · exp(z_h · t_c). This is exponential tilting / raking where the
  tilt coefficients are *predicted from satellites* instead of matched to
  observed margins. Implied county rate r̂_c = Σ_h w_ch p_h / Σ_h w_ch u_h.
- **Training**: minimize the state-equal-weighted MEAN squared rate error —
  Σ_c v_c (r̂_c − y_c^SAIPE)² with v_c = (1/n_{s(c)})/S normalized to sum to
  one — plus λ‖W‖². λ is parameterized against this normalized data term
  (decided under verification finding VMICRO-003; the normalized form keeps
  λ's meaning stable as the training-state count varies across folds). λ
  tuned per outer fold by inner LOCO over training states (one fit per
  sampled held-out state, scores averaged — the paper's per-fold mtry
  discipline; VMICRO-004/H-01 fix). Torch, full-batch.
- **Inference for held-out s**: compute t_c for its counties (frozen scaler),
  weights over the national pool, normalize county person totals to WorldPop
  county population, then **anchor**: scale poor households' weights by α
  (uniformly across counties) so the state poverty rate equals the ACS
  1-year state rate. Note: odds_c → α·odds_c is exactly a logit shift, so the
  micro anchor is the same monotone operation as the paper's — rankings
  invariant, level absorbed by construction.
- Output: county rates AND the weighted microdata (which also yields deep
  poverty, child poverty, etc. — the "free statistics" the area method cannot
  produce; validate child (5-17) poverty against SAIPE's 5-17 series as a
  bonus panel).

### C. References for the ladder

Lottery (X), area-LOCO, micro-LOCO, area in-state, C(0.30), min(1, X/p) —
mirroring Table 2, plus the ACS-noise ceiling below.

## Metrics

Implement exactly the five metrics of paper Section 2.6 as recorded in
`NOTES/paper_notes.md` (`src/povmap/metrics.py`): MSE = bias² + cMSE; full and
tail-40 Spearman (tail = poorest 40% of counties by ACTUAL rate); dispersion
ratio; area-counted recall at X=0.30 (200 randomized tie-break replicates);
population-weighted recall at X=0.30 with fractional marginal county, C(X),
min(1, X/p); unweighted across-county Gini of predicted vs actual rates;
LOCO-conformal 90% intervals (calibration pool = other folds' anchored
absolute residuals, k-th order statistic with k = min(n, ⌈(n+1)(1−α)⌉)).

**Benchmark noise floor (US bonus, `src/povmap/uncertainty.py`)**: ACS 5-year
county MOEs → σ_c = MOE/1.645; simulate pairs of independent noisy draws of
the benchmark; the expected metric between two draws (200 replicates) is the
ceiling any method could attain against a noisy benchmark. Compute for full
Spearman, tail-40 Spearman, and pop-weighted recall; same exercise with SAIPE
90% CIs. Report alongside every comparison so "distance from ceiling" is
honest.

## Validation data (never calibration for the held-out state)

- Primary: SAIPE 2022 county all-ages poverty rates (+ 90% CIs, + 5-17 rates).
- Secondary: ACS 2018–2022 5-year S1701 county rates (+ MOEs).
- Anchors: ACS 2022 1-year S1701 state rates (+ MOEs).
- Metrics population weights: SAIPE poverty-universe / Census county
  population (validation-side truth); model-side normalization uses WorldPop.

## Data contracts (one agent per source)

County universe: `data/processed/counties.parquet` (GeoParquet; lower 48 +
DC; columns `geoid` (5-char str), `state_fips`, `name`, `aland`, geometry) —
built by `src/povmap/data/geo.py` before fan-out. Feature files:
`data/processed/features_<source>.parquet`, column `geoid` + prefixed feature
columns. Each module exposes `fetch()` (idempotent download into
`data/raw/<source>/`) and `build()` (write parquet), has a
`tests/data/test_<source>.py` (skips if parquet absent; asserts coverage
≥ 3,100 of the 3,109 counties, no all-NaN columns, plausible ranges), and a
`data/notes/<source>.md` note. Vintages target ~2020–2022 (SAIPE 2022).

| source | module | prefix / columns | plan (fallbacks in module notes) |
|---|---|---|---|
| geo | geo.py | counties.parquet | Census cartographic cb_2022_us_county_500k |
| nightlights | nightlights.py | ntl_mean/min/max/sum | Li et al. harmonized global VIIRS-like annual (figshare, login-free), 2021; fallback EOG VIIRS V2 if credentialed |
| population | worldpop.py | pop_sum/mean/min/max | WorldPop USA 1km 2020 (or GHS-POP 2020 fallback) |
| builtup | ghsl.py | built_sum/mean/min/max | GHS-BUILT-S R2023A epoch 2020, 1km global (JRC direct) |
| cropland | cropland.py | crop_mean (+what the source supports) | NLCD 2021 cultivated-crops % per county (EPA EnviroAtlas county CSV or MRLC zonal; WorldCover 10m too heavy — documented substitution) |
| rainfall | chirps.py | rain_mean/min/max/sum | CHIRPS v2 annual, mean of 2018–2022, 0.05° (UCSB direct) |
| elevation | elevation.py | elev_mean/min/max | GMTED2010 30-arcsec mean grid (USGS direct) |
| ndvi | ndvi.py | ndvi_annual_avg/peak/trough/amplitude | NASA NEO MOD13 monthly 0.1° 2022 → seasonal means (note coarse resolution; MOD13C2 0.05° if Earthdata token) |
| worldclim | worldclim.py | tavg_annual_mean/tavg_seasonal_range | WorldClim 2.1 tavg monthly normals 2.5-arcmin → seasonal means |
| saipe | saipe.py | saipe_county_2022.parquet: geoid, pov_rate_all, ci90_lo/hi, pov_rate_517, pop_universe; saipe_state_2022.parquet | Census SAIPE API (CENSUS_API_KEY in env) or flat files |
| acs | acs.py | acs5_county_poverty.parquet: geoid, rate, moe90, universe; acs1_state_poverty.parquet: state_fips, rate, moe90 | Census ACS API S1701/B17001 |
| cps | cps.py | cps_households.parquet: hh id, state_fips, weight, u_cnt, p_cnt, z-columns | Census CPS ASEC 2023 public-use csv (asecpub23csv.zip); poverty from OFFPOV/OFFPOVUNIV; composition from person records |

Excluded vs paper: HREA (no US coverage), OpenCellID (manual/key-gated) —
both dropped from the candidate pool, documented. Our candidate pool (~27)
then passes the same |r|>0.80 filter to ~20 kept features.

## Deliverables

`results/` tables mirroring Table 2 (information ladder) + tail-40 panel +
dispersion panel + conformal panel + noise-floor panel; per-fold parquet of
predictions; writeup `results/WRITEUP.md`. Everything reproducible via
`scripts/run_priority.py`.
