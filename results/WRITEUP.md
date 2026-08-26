# Microlevel vs area-level poverty-map transfer: a US LOCO prototype

**EXPLORATORY.** This benchmarks a research idea against
"Toward a Granular and Comparable Global Poverty Map" (Garcia Rojas, Nguyen
& Lakner, World Bank, 2026-07-31 draft, marked *preliminary — do not cite*).
Nothing here is a claim about that paper's setting; the US analog differs in
ways listed under limitations, and the paper's numbers may move.

## The question

The paper transfers **P(poverty rate | satellite features)** across borders:
fit area-level models (ordered beta multilevel; random forest) on other
countries' official SAE poverty maps, predict the held-out country's map
from its features, anchor the level to one published national headcount.
Documented failure modes: dispersion compression (predicted/actual SD 0.65;
predicted area Gini 0.14 vs 0.24), tail-rank collapse (Spearman 0.205 in the
poorest 40% of areas vs 0.651 overall), and a level error the anchor removes.

The idea tested here transfers **P(household composition | satellite
features)** instead: a spatial-allocation model reweights the country's own
national survey microdata into areas — supervised on training areas so that
implied area poverty rates match their official maps — and the held-out
region's own survey supplies the income distribution. Satellites only decide
who-lives-where; the level is a survey margin by construction.

## US analog

states = countries (48 lower-48 folds; DC training-only), counties = areas
(3,109), SAIPE 2022 = the official SAE maps (validation only for a held-out
state), CPS ASEC 2023 (55,289 households) = the national survey, ACS 2022
1-year state poverty rate = the published headcount anchor. Both approaches
receive exactly the same information for a held-out state: county satellite
features, training states' SAIPE maps, the state anchor, and gridded
population. The micro approach additionally uses the national CPS pool —
deliberately: the survey exists in every real scenario and area-level
transfer leaves it unused.

Estimators mirror the paper: beta multilevel with state random intercept +
random slope on night lights (the ordered-beta boundary machinery is
inactive in US data — no county at 0 or 1), transfer predictions
marginalized over the random effects (their compression mechanism,
reproduced deliberately); random forest with 1,000 trees and per-fold
inner-LOCO mtry tuning; per-county 1/n_s training weights; the same
monotone logit-shift anchoring; LOCO-conformal 90% intervals calibrated on
the other folds' anchored residuals. The micro allocator is an exponential
tilt over household composition (demographics only — no income variables)
whose county tilt coefficients are a linear map of the standardized
features, trained by state-equal MSE against training-state SAIPE rates,
with per-fold inner-LOCO ridge tuning. Tilt-map fitting uses a seeded
25,000-household subsample of the pool (recorded in run_config.json); rate
prediction reweights all 55,289 households.

Metrics are the paper's Section 2.6 five, implemented to the letter and
adversarially verified against the recorded definitions: MSE = level
(bias²) + pattern (centred), full and tail-40 Spearman, dispersion ratio,
area-counted and population-weighted recall at a 30% budget with the
concentration ceiling C(0.30) and arithmetic ceiling min(1, X/p), and
conformal coverage/width. One US addition: the ACS/SAIPE margins of error
give a **benchmark-noise ceiling** — the score a *perfect* method would get
against a benchmark this noisy — which the paper's setting cannot compute.

## Results

Run: `results/run2` (48 folds, corrected code after the adversarial
verification pass — see "verification history" below; full tables in
`results/run2/summary.md`). Panel numbers below are unweighted means over
the 36-fold core panel (states with ≥ 25 counties); the all-48 panel tells
the same story.

### Information ladder (population-weighted recall at X = 0.30)

| Data available | US (core, 36 folds) | Share of gain | Paper (SSA, 11) |
|---|---|---|---|
| Official SAE map (C(0.30)) | 0.405 | 100% | 0.470 |
| Area transfer, random forest (LOCO) | 0.363 | 60% | 0.413 |
| In-state remote sensing (RF) | 0.341 | 39% | 0.447 |
| In-state remote sensing (beta) | 0.336 | 34% | 0.438 |
| Micro allocation transfer (LOCO) | 0.335 | 33% | — |
| Area transfer, beta multilevel (LOCO) | 0.331 | 30% | 0.415 |
| Lottery | 0.300 | 0% | 0.300 |
| Arithmetic ceiling min(1, X/p) | 1.000 | — | 0.598 |

Three readings. (1) **Borrowed RF maps target well in the US** — 60% of the
achievable gain, in the neighbourhood of the paper's 68%, on much thinner
headroom (C = 0.405 vs 0.470). (2) **Transfer beats the in-state
references here** — the reverse of the paper's ordering. Every US "country"
is small by their standards (25–254 areas vs their ~200–1,400), while the
transfer pool holds ~3,000 counties; the paper itself fits no in-country
reference below its 150-area threshold, consistent with in-country
references degrading at small n. (3) **The corrected beta multilevel is the weakest transfer** —
its marginalization over now-honestly-estimated random effects compresses
hard (dispersion ratio 0.40); the paper's own RF-vs-multilevel gap points
the same direction in-country (0.447 vs 0.438).

### Rank quality, dispersion, and the noise ceiling (core panel means)

| | Beta (LOCO) | RF (LOCO) | Micro (LOCO) | Noise ceiling (SAIPE) | Paper beta |
|---|---|---|---|---|---|
| Spearman, full | 0.32 | 0.49 | 0.33 | 0.79 | 0.651 |
| Spearman, tail-40 | 0.19 | 0.31 | 0.21 | 0.60 | 0.205 |
| Dispersion ratio | 0.40 | 0.52 | **0.66** | — | 0.65 |
| Area Gini, predicted (actual 0.161) | 0.057 | 0.083 | **0.113** | — | 0.14 (act 0.24) |
| MAE | 0.035 | 0.030 | 0.045 | — | 0.139 |
| Level share of MSE | 11% | 6% | 22% | — | 31% |

The dispersion column is the micro result: **the allocation approach
recovers substantially more spatial dispersion than either area-level
transfer** (0.66 vs 0.52/0.40) and the closest predicted area Gini — the
distribution-shape failure the paper documents (their 0.65 dispersion,
0.14-vs-0.24 Gini) is exactly where reweighting real microdata helps, even
though its targeting recall only matches the beta transfer. The noise
ceilings are the other headline: simulated from SAIPE's own published CIs,
a PERFECT method would average 0.60 tail-40 Spearman (ACS 5-year: 0.68) —
so RF's 0.31 is ~52% of what is measurable at all. In any setting with a
noisy benchmark the attainable tail-40 Spearman sits well below 1, so raw
tail-40 values understate every method — a ceiling the paper's SSA
setting has no published benchmark CIs to compute.

### Uncertainty (LOCO-conformal, 90% nominal, core panel)

| | Coverage | Mean width |
|---|---|---|
| Random forest | 0.907 | 0.127 |
| Beta multilevel | 0.905 | 0.152 |
| Micro allocation | 0.937 | 0.241 |
| Paper (beta, 11 folds) | 0.892 | ~0.56 |

The paper's honest-error-bars result replicates: coverage at or above
nominal for all three methods, at a quarter to half their interval width.
Micro's wider, over-covering intervals reflect its larger cross-fold
residual spread — honest, if conservative.

### Verification history (read before trusting any number)

Two independent adversarial verification passes by a second AI reviewer
(GPT-5.6) re-derived every metric from the recorded paper definitions and audited
the harness; findings reports live in `tests/verify/*_FINDINGS.md`. The
material catch: placing the paper's fractional 1/n_s weights inside the
marginal-likelihood integrand collapses the random-effect variances
(synthetic σ_u 0.4 → 0.0003), degenerating the beta transfer — fixed by
weighting each state's marginal log-likelihood outside the integral
(DESIGN.md records the decision). Ten further findings (anchor clipping,
micro tilt clamp, mass-anchor identity, tuning protocol, in-state
anchoring/tuning leaks, seed threading, tail-40 boundary ties) were fixed;
the run1 results predating the fixes are kept only as a record. Suite:
149 tests + 2 documented xfails, green.

## Limitations and honest caveats

- **Different geography, different benchmark.** US counties vs SSA
  districts; SAIPE is itself a model (its 90% CIs define part of our noise
  ceiling); US poverty rates span ~3–42% vs their 1–100%. Side-by-side
  numbers are context, not a horse race with the paper.
- **Feature substitutions** (all documented in data/notes/): NPP-VIIRS-like
  V2 for Black Marble; Annual NLCD 2021 cultivated crops (class 82) for
  ESA WorldCover cropland; NEO 0.1° NDVI (coarse);
  WorldClim normals; no HREA (no US coverage), no OpenCellID (key-gated).
  19 features survive the paper's |r| > 0.80 filter vs their 20.
- **Concept joints.** CPS official poverty feeds the micro pool while SAIPE
  targets an ACS-based concept; the state anchor (ACS 1-year) absorbs the
  level but not any composition-gradient differences between instruments.
- **The micro method sees more data** (the national survey pool). That is
  the point being tested, not a bug — but it means the comparison is
  "area-only vs area+survey", not two equal-input algorithms.
- The paper is a preliminary draft; its numbers may move.

## Reproduce

```bash
uv sync && uv run python scripts/run_priority.py && uv run python -m povmap.summarize results/run2
```
