# Verification: area model and LOCO harness/leakage audit

Date: 2026-08-25  
Status: **FAIL overall; two area-model findings are verification-blocking.**  
Ground truth: `CLAUDE.md`, `NOTES/paper_notes.md`, and `DESIGN.md`, read in full before review.  
Scope rule observed: no `src/` file was edited.

## Executive verdict

The marginal likelihood itself is constructed correctly. On a non-diagonal
random-intercept/random-slope case with exactly 2 states x 3 counties x 1
feature, the module's 2-D Gauss-Hermite log marginal likelihood agrees with
independent SciPy `dblquad` to `1.99e-08`, comfortably inside the required
`1e-4`. The beta parameterization, logit link, Cholesky transform, random
slope on the designated night-lights column, and `1/n_s` weights inside the
state integrand all check out.

The production-weighted estimator nevertheless fails the required synthetic
recovery check. On an ordinary 40-state x 30-county panel, the fitted
coefficient correlation is `0.9982`, but `sigma_u` collapses from true `0.4`
to the `exp(-8) = 0.000335` lower guardrail (99.92% relative error). Independent
likelihood evaluation confirms this is the fractional likelihood's preferred
solution, not merely a bad optimizer basin. The same data fitted without the
fractional weights recover `sigma_u = 0.3047` (23.82% error). This is preserved
as a strict xfail, not hidden by weaker assertions.

A second strict xfail shows that an LBFGS failure in the slope fit is swallowed
and labeled `random_slope`; it does not invoke the paper's intercept-only
convergence fallback. Transfer marginalization is otherwise implemented
correctly and exactly reproducible, but a near-zero fitted `Sigma_hat` makes
the intended random-effect compression mechanism degenerate toward the fixed
sigmoid.

The outer held-state leakage boundary largely passes. Failures remain in the
full `ntl_mean` exemption, the shape of lambda tuning, in-state RF assessment,
in-state anchoring, DC enforcement, and seed/config threading.

## Verification command

```text
UV_CACHE_DIR=/private/tmp/povmap-loco-uv-cache uv run pytest tests/test_area_model.py tests/verify -q
58 passed, 11 xfailed, 1 warning in 15.18s
real 20.48s
```

The command exited 0 and is well under 90 seconds. This audit contributes 9
passes and 2 strict xfails: 8 passes/2 xfails in `tests/test_area_model.py` and
1 pass in `tests/verify/test_verify_harness.py`. The other 49 passes and 9
xfails are concurrent user-owned verification tests already present under
`tests/verify/`. Ruff passes for both test files added by this audit.

## Part 1: `src/povmap/area_model.py`

### Target verdicts

| Target | Verdict | Evidence |
|---|---|---|
| Interior beta likelihood and logit link | **PASS** | `area_model.py:273-307` forms `eta`, `mu = sigmoid(eta)`, `a = mu*phi`, `b = (1-mu)*phi`, and the correct beta log density. All synthetic outcomes are interior. |
| 2-D GH marginalization and Cholesky transform | **PASS** | `area_model.py:257-267,282-295,311-313`. A fitted non-diagonal `L = [[0.28536883, 0], [-0.04999999, 0.14268441]]` gives GH9 log likelihood `1.8454273083` versus `dblquad` `1.8454273282`; absolute difference `1.99e-08`. Intercept-only GH9 versus 1-D `quad` differs by `3.80e-09`. |
| `1/n_s` weights inside each state integrand | **PASS construction; FAIL recovery** | The placement at `area_model.py:308-313` is correct. On the tiny case, moving the weights outside gives `1.8776200934`, not the module's `1.8454273083`. The resulting fractional likelihood fails random-effect recovery; see AM-01. |
| Night-lights random slope and intercept fallback path | **PARTIAL** | The slope term is correct at `area_model.py:291-295`, and a forced `BetaFitError` exercises the fallback at `area_model.py:191-198`. Actual optimizer/convergence failures are not converted to `BetaFitError`; see AM-02 and AM-03. |
| `transfer_predict` fixed effects + joint `Sigma_hat` MC | **PASS for valid inputs** | `area_model.py:421-433` uses only fixed `eta0`, seeded standard-normal draws transformed by fitted `L`, and both `u` and `v*ntl`. Independent reconstruction agrees to `2.28e-15`; repeated calls with the same seed are exact. Dropping `v` changes predictions by up to `0.002738`, proving it is active. Valid-case range was `[0.17785, 0.56023]`. Input/range edges fail; see AM-06. |
| Dispersion compression | **PASS test, with a mechanism caveat** | The requested SD comparison passes at `tests/test_area_model.py:235-244`. Under production weighting, however, both fitted RE scales collapse near zero, so this becomes mostly fixed-effect compression rather than meaningful marginalization over learned heterogeneity. |
| RF, mtry, in-state API checks | **PASS mechanics** | `tune_mtry_inner_loco` returns a supplied grid member; `fit_rf` responds strongly to sample weights; in-state beta/RF outputs are finite and input-aligned. The in-state harness has separate tuning/anchoring findings below. |
| Torch scalar-conversion warning | **Benign but fix-worthy** | `area_model.py:332-333` converts a requires-grad tensor only for checkpoint comparison; `loss.backward()` at line 335 still uses the intact graph. The warning is reproduced in production `results/run1/run.log` and the focused test. Use one detached scalar value. |

### Numerical construction check

The independent integral was evaluated over two independent standard normals
and applied the fitted Cholesky transform exactly once:

```text
tiny panel: 2 states x 3 counties x 1 feature
weights: 1/3 per county, inside conditional state log density
L: [[ 0.2853688278, 0.0000000000],
    [-0.0499999945, 0.1426844149]]
Sigma off-diagonal: -0.01426844
module GH9 log marginal likelihood: 1.8454273083212875
SciPy dblquad log marginal likelihood: 1.8454273281954316
absolute difference: 0.0000000198741441
outside-weight alternative: 1.87762009337
```

The committed test uses a 17-node, no-optimization variant to isolate only the
quadrature construction and agrees to approximately `5e-15` at
`tests/test_area_model.py:97-153`.

### Findings

#### AM-01 — High, verification-blocking: fractional weights collapse the learned random effects

**Evidence:** `area_model.py:308-313`; guardrail at
`area_model.py:61-62,274,278,285-287`; strict recovery check at
`tests/test_area_model.py:174-198`.

**Demonstrated scenario:** 40 states x 30 counties, 6 features, true
`sigma_u=0.4`, `sigma_v=0.2`, `phi=35`, deterministic seed 20260825.

```text
fit                         beta corr   sigma_u     rel. error   sigma_v    phi
production weights 1/30     0.998232    0.00033546  99.92%       0.000348   15.388
unweighted diagnostic       0.999523    0.304724    23.82%       0.244939   32.915
```

This is structural rather than merely an optimizer-local result. In a separate
40x30, 4-feature panel with true `sigma_u=0.5`, `sigma_v=0.2`, and `phi=18`,
source-equivalent GH25 gives weighted pseudo-log likelihood `14.517541` at the
true `L`, `20.444469` at `L=0`, and `27.281020` at the fitted boundary solution
(higher is better). Four additional settings with true `sigma_u` from `0.8`
to `1.5` also converged to `exp(-8)`.

**Impact:** the required `sigma_u` recovery tolerance cannot honestly pass,
and transfer prediction marginalizes over essentially no learned state
heterogeneity. This undermines the fidelity of the primary comparator even
though the code matches the stated inside-integrand weighting contract.

**Suggested fix:** resolve the conflict at the estimator-design level before
using results. Verify the paper/glmmTMB weighting semantics and simulation
behavior. Candidate alternatives include integrating the ordinary county
likelihood and balancing state marginal log likelihoods outside the integral,
or deriving a normalized fractional/power likelihood. Either changes the
current ground-truth contract and therefore requires an explicit DESIGN
decision, followed by the unchanged 40x30 recovery test.

#### AM-02 — High: convergence failure does not trigger the paper's fallback

**Evidence:** the outer fallback catches only `BetaFitError` at
`area_model.py:191-198`. `_fit_spec` swallows every LBFGS exception at
`area_model.py:338-356`, restores a finite Adam checkpoint, and raises only
for non-finite loss/parameters at `area_model.py:357-365`. It never checks an
optimizer status, terminal gradient, bound hit, or identifiability.

**Demonstrated scenario:** force the first slope LBFGS call to raise. The model
returns `spec_used='random_slope'`; it does not attempt the intercept fit. Even
`adam_iter=0, lbfgs_iter=0` is accepted as a successful random-slope fit.
`tests/test_area_model.py:282-319` is a strict xfail. The separately forced
`BetaFitError` test at lines 247-279 proves the fallback wiring itself works.

**Impact:** paper-style fallback on slope nonconvergence is not implemented in
practice. A failed or boundary slope fit can silently enter transfer results.

**Suggested fix:** make optimizer failure explicit, retain convergence
diagnostics, and raise `BetaFitError` for an LBFGS failure, excessive terminal
gradient, non-identifiable slope, or variance at a guardrail. Then exercise the
existing intercept-only retry and persist `spec_used`/diagnostics per fold.

#### AM-03 — Medium: an unidentifiable slope retains arbitrary initial variance

**Evidence:** slope scale initializes to `0.15` at `area_model.py:248-252` and
enters the likelihood only through `v*ntl` at `area_model.py:291-295`; there is
no slope-variation/identifiability check before accepting the fit.

**Demonstrated scenario:** all training `ntl` values are zero. `sigma_v`
remains the arbitrary `0.15` initialization, the model is labeled
`random_slope`, and applying it to nonzero held-state `ntl` changes transfer
predictions by as much as `0.0193`.

**Suggested fix:** if the training night-lights column has zero or negligible
variance, skip the slope specification and fit the intercept-only model. Treat
an unidentified/boundary slope as a convergence failure.

#### AM-04 — Medium: in-state beta failures can hide programming errors

**Evidence:** `area_model.py:653-661` catches every `Exception` and substitutes
the training-fold mean. `loco.py:231-239` consumes only the predictions and
discards the returned `notes`.

**Demonstrated scenario:** any unexpected regression error, including a
`NameError` like the already-fixed `expit_np` issue, is converted into finite
fold-mean predictions. The fold runner exposes no failure flag, so a broken
comparator can look valid.

**Suggested fix:** catch `BetaFitError` (and narrowly defined numerical errors)
only. Propagate programming errors. Store reference notes/fallback counts in
fold metrics and the final summary.

#### AM-05 — Low: computed warm starts are unused

**Evidence:** `su_init` and `phi_init` are calculated at
`area_model.py:223-234`, but parameters are hardcoded to `phi=10`,
`sigma_u=0.3`, and `sigma_v=0.15` at `area_model.py:246-255`.

**Demonstrated scenario:** a panel produced `su_init=1.1624` and
`phi_init=24.6494`; a no-update fit still stored `0.3`, `0.15`, and `10`.

**Suggested fix:** initialize `log_phi` from `phi_init` and the intercept scale
from `su_init`; derive or conservatively initialize the slope scale. This does
not solve AM-01, whose objective genuinely favors zero variance.

#### AM-06 — Low: transfer input/range contract is not enforced

**Evidence:** `area_model.py:424-433` casts `n_draws` without requiring it to
be positive and does not clip returned means.

**Demonstrated scenario:** `n_draws=0` returns NaNs after division by zero.
With extreme finite `X` (`+/-1e6`), `expit` returns exact 0 or 1, rather than a
strictly interior result. A direct `re='intercept'` fit also requires an
irrelevant `ntl_idx` because `area_model.py:177-186` applies the slope input
check to every random-effects specification.

**Suggested fix:** validate an integer `n_draws >= 1`; decide and document
whether transfer output promises `[0,1]` or `(0,1)` and clip if strict interior
is required; require `ntl_idx` only for `re='slope'`.

#### AM-07 — Low: requires-grad scalar warning is noisy, not an autograd bug

**Evidence:** `area_model.py:332-335`.

**Demonstrated scenario:** the warning fires once, but parameters update and
`loss.backward()` succeeds because scalar conversion is used only for a Python
comparison and does not replace/detach `loss`.

**Suggested fix:** compute `loss_value = loss.detach().item()` once, then use it
for both the comparison and `best` assignment.

## Part 2: leakage and harness checklist

| Item | Verdict | File:line evidence and audit result |
|---|---|---|
| (a) FoldScaler training-only and frozen | **PASS** | Outer split: `loco.py:137-138`; fit on `train` and frozen transforms: `loco.py:141-142`. `features.py:66-72` learns medians/means/SDs; `features.py:74-76` only applies stored values. |
| (b) X-only global correlation filter; `ntl_mean` exempt | **PARTIAL / FAIL (low)** | Global and X-only passes: `loco.py:57-65` filters features before survey merges; `features.py:37` excludes identifiers. `ntl_mean` is excluded from candidate pairs at `features.py:40-45` but still enters drop scoring at `features.py:52-54`, so it is not held out entirely. The committed 19-column result is unchanged under strict exemption and includes `ntl_mean`. |
| (c) Held-state inference information set | **PASS** | Training labels only at `loco.py:137,144,165-175,193-223`. Held features, WorldPop, and ACS1 anchor at `loco.py:153,156-159,167-178,224-226`. Held SAIPE/ACS5 appear only in the explicitly labeled in-state reference (`loco.py:229-239`), metrics (`loco.py:241-260`), and validation output (`loco.py:265-267`). The national CPS pool is the DESIGN exception. |
| (d) Lambda tuning states | **PASS leakage boundary; FAIL inner-LOCO protocol** | The outer state is removed at `loco.py:137`; only training arrays/codes enter tuning at `loco.py:186-207`. `micro_model.py:439-447` samples only supplied training state codes. But lines 444-465 hold all sampled states out together and fit once per lambda, not one LOCO fold per state. |
| (e) LOCO conformal | **PASS** | Canonical methods are anchored at `loco.py:169,178,226` and selected at `summarize.py:13`. `summarize.py:56-62` forms absolute `(anchored prediction - SAIPE)` residuals; `summarize.py:63-65` excludes evaluated fold `h`; lines 66-69 evaluate only `h`. |
| (f) CPS county identifiers | **PASS** | Requested raw fields at `cps.py:42-55` and written fields at `cps.py:172-186` contain state but no county-resolved geography. Actual artifact: 55,289 x 19; only geographic column is `state_fips`; no county, GEOID, PUMA, tract, block, MSA, or CBSA. |
| (g) In-state reference containment/label | **PASS containment; comparator caveats** | Own-state SAIPE enters at `loco.py:229-239`; keys are `beta_instate`/`rf_instate`; `summarize.py:145-150` labels them “In-state remote sensing.” Its RF tuning is optimistic (H-02), and canonical outputs are not anchored (H-03). |
| (h) `run_fold` wiring | **FAIL overall** | Alignment passes at `loco.py:138-145,262-268`; transfer anchoring uses WorldPop at `loco.py:153,169,178,226`; metric population is SAIPE `pov_universe_all` at `loco.py:154,257-259`; weights are exactly `1/n_s` at `loco.py:148-151` (each TX training state summed to `1 +/- 4e-16`, including DC). In-state anchoring is missing, and DC train-only is not an API invariant. |
| (i) Seeds threaded | **FAIL, though defaults are deterministic** | `cfg.seed` is omitted/hardcoded for transfer MC (`loco.py:167`), mtry (`172-174`), final RF (`175`), lambda (`204`), household subsampling (`212-223`), in-state CV (`236`), and metric tie breaking (`117-118`). Cache reuse at `loco.py:286-293` is configuration-blind. |

### Harness findings

#### H-01 — Medium: `tune_lambda` is a group holdout, not inner LOCO

**Evidence:** `loco.py:186-207`; `micro_model.py:439-465`.

**Scenario:** with default `n_inner=6`, each lambda gets one fit that trains on
roughly 42 states and validates the pooled six states. Required sampled inner
LOCO would run six fits per lambda, each training on roughly 47 states and
validating one state, then average state-level loss. These procedures can pick
different penalties.

**Suggested fix:** iterate over sampled held states as
`area_model.py:529-546` does for mtry and average the per-state scores.

#### H-02 — Medium: in-state RF assessment leaks evaluation labels into tuning

**Evidence:** `area_model.py:626-642` scales the full state and chooses mtry
with every county label. The same five-fold partition is used for reported OOF
predictions at `area_model.py:648-670`.

**Scenario:** a county's own `y` can change global `best_m`, which changes that
county's purported OOF prediction. Full-state feature statistics also enter
the tuning transformations despite the inner-training scaler rule.

**Suggested fix:** within each reported outer county split, tune mtry using
only its training counties with scalers fitted inside the nested folds.

#### H-03 — Medium: in-state methods are not anchored

**Evidence:** `loco.py:231-239` stores reference predictions directly;
`summarize.py:145-154` consumes them as canonical ladder methods.

**Demonstrated Texas artifact:** WorldPop-weighted target and means from
`results/run1/folds/48_{preds,metrics}.parquet`:

```text
ACS1 target     0.140000000000000
beta            0.139999999999998
rf              0.139999999999997
micro           0.139999999999985
beta_instate    0.234900677608493   gap +0.094900677608493
rf_instate      0.137177382298055   gap -0.002822617701945
```

**Suggested fix:** retain `*_instate_raw` if desired, then anchor canonical
`*_instate` with `wpop_te` and `anchor_target`. Rank metrics are invariant, but
level metrics are not. (A monotone logit shift also changes raw SD, so report
the intended anchored dispersion consistently.)

#### H-04 — Low/medium: DC train-only is a default, not an invariant

**Evidence:** default state list excludes DC at `loco.py:78`, but `run_fold`
has no guard at `loco.py:126-139` and custom states pass through at
`loco.py:284-293`.

**Demonstrated scenario:** `run_fold('11', build_dataset(with_cps=False),
cfg={'skip_area': True})` succeeds with one prediction row for GEOID 11001.

**Suggested fix:** reject state `11` in `run_fold`, validate custom `run_all`
states, and explicitly prevent DC from entering inner validation selections.

#### H-05 — Low/medium: fold seed and cache configuration are not threaded

**Evidence:** `loco.py:167,172-175,204,212-223,236,286-293`.

**Scenario:** `cfg={'seed': 123}` still uses seed 0 for most stochastic paths.
Changing seed/config while reusing an output directory silently accepts cached
fold files based only on existence.

**Suggested fix:** resolve one fold seed, pass it to every stochastic helper
(including metrics), record resolved configuration in fold metadata, and
validate a configuration hash before accepting checkpoints.

#### H-06 — Low: `ntl_mean` influences feature deletion despite exemption

**Evidence:** `features.py:40-54`.

**Demonstrated scenario:** for a valid correlation matrix over
`[a,b,ntl_mean]` with `corr(a,b)=.9`, `corr(a,ntl)=.6`, and
`corr(b,ntl)=.8`, current mean-correlation scoring drops `b` and returns
`[a,ntl_mean]`. With a true full exemption, `a` and `b` tie on `.9`; the
existing tie rule drops `a`, returning `[b,ntl_mean]`. The committed data's
19-column set is unchanged under the corrected calculation.

**Suggested fix:** use the non-exempt `sub` columns, not all `keep` columns,
for the score sets at `features.py:52-53`.

## Cheap end-to-end and artifact checks

`build_dataset(with_cps=False)` succeeded with:

```text
counties: 3,109
evaluation states: 48
features retained: 19
ntl_mean retained: yes (index 10)
CPS loaded: no
```

This is encoded in `tests/verify/test_verify_harness.py`.

The committed `cps_households.parquet` has 55,289 rows and 19 columns. It has
`hh_id` and `state_fips`, but no county-level or finer geographic identifier.

## Files added by this audit

- `tests/test_area_model.py`
- `tests/verify/test_verify_harness.py`
- `tests/verify/AREA_MODEL_LOCO_FINDINGS.md`

No source file was changed by this audit.
