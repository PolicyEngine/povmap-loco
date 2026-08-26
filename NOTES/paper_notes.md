# Benchmark paper: exact definitions and headline numbers

Source: "Toward a Granular and Comparable Global Poverty Map: Remote-Sensing and
Estimation Across Borders", Diana C. Garcia Rojas, Minh C. Nguyen, Christoph
Lakner, 2026-07-31, **Preliminary — do not cite**. Read in full on 2026-08-25
(IARIW 2026 conference draft). Everything below is paraphrased from that
read; page/section pointers included. Metric code in this repo must match
these definitions exactly. Because the draft is preliminary, these notes
keep panel-level values only — per-country detail stays with the paper, and
every number may move.

## Their setup (Section 2)

- 13 SSA countries' official SAE poverty maps, areas = lowest admin level
  (districts/communes; 6,914 areas across the 11 reported countries),
  2009–2014, each map rescaled from the national poverty line to $2.15/day
  2017 PPP via an L1-matching threshold search with province-shape
  preservation; areas over 1 capped and excess redistributed (Section 2.1).
- 11 reported folds: MLI, MOZ, MWI, NER, NGA, RWA, SEN, SWZ, TGO, UGA, ZMB.
  GNB (38 areas) and ZAF enter training pools only (below their 150-area
  threshold for an in-country reference / not comparable).
- 20 features surviving a |r| > 0.80 correlation filter (caret::findCorrelation)
  applied to ~30 candidates from 10 sources (Appendix Table A1): night lights
  (Black Marble VNP46A4: mean/min/max/sum; `ntl_mean` held OUT of the filter —
  it carries the random slope), WorldPop population (sum/mean/min/max;
  pop12_sum later dropped, r=0.968 with WorldPop count), HREA electrification
  (mean/min/max), GHSL built-up surface R2023A ~1km (sum/mean/min/max), ESA
  WorldCover cropland % (mean/sum/min/max), OpenCellID towers (sum, mean
  density), CHIRPS annual precipitation (mean/min/max/sum), elevation
  (mean/min/max), MODIS NDVI monthly → seasonal means DJF/MAM/JJA/SON →
  annual_average, peak, trough, amplitude (peak − trough), WorldClim monthly
  temperature normals → annual mean + seasonal range (hottest minus coldest
  season mean). A survey-to-imagery temporal-gap feature also enters.
- **Leakage discipline (Section 2.2):** per fold, feature means, SDs, and
  imputation medians are computed on the 12 training countries only and
  applied frozen to the held-out country.
- **Primary estimator (2.3):** ordered beta regression (glmmTMB; Kubinec 2023).
  y in [0,1] = mixture of point masses at 0/1 and an interior Beta, via
  cutpoints k1 < k2 on the linear-predictor scale, F = logistic CDF:
  P(y=0) = 1 − F(η − k1); P(y=1) = F(η − k2); interior otherwise, with
  y ~ Beta(μφ, (1−μ)φ), μ = F(η). Linear predictor η_ic = x'β + u_c + v_c·ntl,
  (u_c, v_c) ~ N(0, Σ) country random intercept + random slope on ntl_mean;
  fallback to intercept-only when the slope spec fails to converge (fired in
  3 of 13 countries). **Country weighting:** each area in country c gets
  weight 1/n_c so every country contributes total weight 1.
  **Transfer prediction marginalizes the country effect:** η⁰ = x'β̂ (fixed
  effects only), draw 5,000 u ~ N(0, σ̂_u²), average the mixture means
  E[y | η⁰ + u, k̂1, k̂2]. This marginalization is the stated mechanism behind
  dispersion compression, and it makes the prediction level-free.
- **Alternative estimator:** random forest (ranger), B = 1,000 trees, mtry
  tuned by LOCO within each outer fold over {4, 6, 10}.
- **In-country reference:** same estimator refit within each country by 5-fold
  CV, skipping countries under 150 areas; standardized on the inner training
  fold. Explicitly "a same-information-set comparator, not an upper bound".
- **Anchoring (2.4):** one monotone logit shift δ_c solved numerically so the
  population-weighted mean of anchored predictions equals the external
  national headcount: ŷ_anchor = F(F⁻¹(ŷ) + δ_c) s.t. Σ w_i ŷ_anchor = ȳ_ext,
  w_i = population share. Monotone ⇒ Spearman and recall at any budget are
  invariant; Δrecall = 0 exactly.
- **Conformal (2.5):** for held-out country h, calibration set pools the
  absolute LOCO residuals of the other 12 countries (residuals computed AFTER
  anchoring), R₋h = {|ŷ_j − y_j| : j ∉ h}, n = |R₋h|. Half-width
  q_h = R₋h^(k), the k-th order statistic, k = min(n, ⌈(n+1)(1−α)⌉), α = 0.10.
  Interval per area: [max(0, ŷ − q_h), min(1, ŷ + q_h)], clipped to [0,1],
  weakly conservative.

## Section 2.6 — the five metrics (implement EXACTLY these)

1. **Error decomposition.** MSE = bias² + cMSE. bias² is the "level" error,
   the centred term cMSE is the "pattern" error. (Within-fold: bias = mean of
   (pred − actual); cMSE = mean squared deviation after removing the mean gap.)
2. **Rank agreement.** Spearman correlation over the full within-country
   distribution, and separately within the poorest 40% of areas (tail-40) —
   the subset that matters for targeting; systematically worse than full.
   (Poorest 40% = by actual poverty rate; Figure 6b language: "the model
   orders the poorest 40% of areas".)
3. **Dispersion ratio.** Ratio of predicted to actual within-country standard
   deviation.
4. **Targeting recall at budget X (area-counted).** Rank areas by predicted
   poverty, take the poorest share X of areas, report the share of the
   truly-poorest X (by actual) that this set captures. Precision = recall by
   construction (same set sizes). Random targeting captures X; perfect
   captures 1; invariant to monotone transforms. X = 0.30. Ties broken by
   averaging 200 randomized replicates.
5. **Population-weighted recall at X.** Order areas by predicted poverty,
   accumulate population until share X of the national total is covered,
   **including the marginal area fractionally so the budget lands exactly on
   X**, and report the share of the country's poor living in the selected set.
   Random returns X; a perfect map returns the concentration-curve value C(X)
   (not 1); the arithmetic ceiling is min(1, X/p) with p the national poverty
   rate — what perfect targeting of individuals would reach. Four reference
   levels: X (none), C(X) (perfect map, geographic), min(1, X/p) (perfect
   individual targeting), 1 (unlimited budget). Ordering areas by poverty rate
   is the provable optimum for the whole-area instrument (fractional knapsack,
   greedy-by-rate), so C(X) is attainable and bounds attainment at 1.

Panel averages are unweighted means over the 11 folds. "Attainment" =
(recall − X) / (C(X) − X), the share of the achievable gain over a lottery.

## Their headline numbers (panel-level comparison targets only)

Table 2 information ladder, population-weighted recall at X = 0.30
(multilevel, anchored, 11 folds):

| Data available                        | Poor reached | Share of achievable gain |
|---------------------------------------|--------------|--------------------------|
| SAE poverty map (perfect, C(0.30))    | 0.470        | 100%                     |
| Remote sensing trained on own map     | 0.438        | 81%                      |
| Remote sensing borrowed (LOCO)        | 0.415        | 68%                      |
| No targeting (lottery)                | 0.300        | 0%                       |

Arithmetic ceiling min(1, 0.30/p) panel mean: 0.598. Area-counted recall:
transfer 0.548, in-country 0.645, random 0.300.

- MSE (multilevel transfer): 0.046 panel average, level share 31%.
- Anchoring: country-averaged MAE 0.182 → 0.139 (−24%); mean per-country
  |bias| 0.113 → 0.025 (−78%).
- Spearman: full 0.651 vs tail-40 0.205 (transfer); in-country 0.764 vs 0.391.
- Dispersion ratio: 0.65 transfer vs 0.80 in-country. Predicted area Gini
  0.14 vs actual 0.24 (unweighted across areas).
- LOCO-conformal 90%: empirical coverage 0.892 average; width ≈ 0.56 on a
  unit outcome.
- RF vs multilevel: transfer pop-weighted recall 0.413 vs 0.415; in-country
  0.447 vs 0.438. RF = better local estimator, worse (or equal) transfer
  estimator.

## US mapping used in this repo

country → state (48 lower-48 folds; DC training-only), area → county,
official SAE map → SAIPE county estimates (SAIPE is the official US SAE
program), national headcount anchor → state-level survey headcount (ACS
1-year state poverty rate), $2.15 rescaling step → not needed (SAIPE is
already one consistent national concept — a US simplification to note),
boundary mass at 1 → absent in US data (all SAIPE county rates interior), so
ordered beta reduces to beta regression with state random effects.
