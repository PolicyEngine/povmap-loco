# Adversarial verification: metrics, uncertainty, anchor, micro model

## Overall verdict

Issues found: five critical contract failures and two minor edge/documentation
failures. All other requested quantities passed independent reference checks.
Repository source was not edited.

| Target | Verdict | Evidence summary |
|---|---|---|
| 1. Core metrics | Issues | MSE decomposition/MAE, tail-40, dispersion, and Gini pass; full Spearman mishandles `n=2`. |
| 2. Targeting | Issues | Fractional recall arithmetic and ceilings pass; random county ordering does not always have expectation `X`, and clipping can change recall. |
| 3. Uncertainty | Pass | Exact conformal index, LOCO pooling, clipping/coverage, exchangeability, independent noise draws, MOE behavior, and documented NaN policy pass. |
| 4. Anchor and micro equivalence | Issues | Targets and interior fixed-population odds equivalence pass; boundary clipping and the documented pooled-mass alpha convention break exact equivalence. |
| 5. Micro mechanics | Issues | Ordinary fixed-parameter rates, row stabilization, loss weights, ridge scope, allocation, and determinism pass; score clipping, loss/ridge scaling, and tuning protocol disagree with `DESIGN.md`. |

## Findings

### ANCHOR-001 — critical — clipping breaks strict rank and micro equivalence

- Location: `src/povmap/anchor.py:3-5,13-15`; affected equivalence claim at
  `src/povmap/micro_model.py:137-142`.
- Demonstrated scenario: for `pred=[0, 5e-5]`, equal populations,
  `actual=[0,1]`, and target `0.20`, the implementation returns equal anchored
  values `[0.20,0.20]`. Area recall changes `1.0 -> 0.545`, and population
  recall changes `0.60 -> 0.33` under the required 200 tie replicates.
- Micro consequence: with raw county rates `[1e-6,0.2]`, equal populations, and
  target `0.10`, rate anchoring returns approximately
  `[9.9938e-5,0.1999001]`. Applying the recovered delta to raw person masses
  returns `[9.9938e-7,0.1999001]`, whose fixed-population mean is `0.09995053`,
  missing the target by `4.95e-5` and failing exact county-rate equivalence.
- Executed tests: `tests/verify/test_verify_targeting_anchor.py:329,342` and
  `tests/verify/test_verify_micro_model.py:179` (strict xfails).
- Suggested fix: do not hard-clip positive interior predictions. Enforce a
  clear strictly-interior input contract (handling exact endpoints explicitly),
  and make the rate and mass paths use the same boundary convention. Score
  targeting metrics from the raw ranks if clipping remains unavoidable.

### VMICRO-001 — critical — elementwise tilt clipping changes the model

- Location: `src/povmap/micro_model.py:316,352`.
- Demonstrated scenario: one feature and one composition dimension produce
  household scores `[80,40,0]`, with only the first household poor. The
  `DESIGN.md` exponential tilt, evaluated stably after subtracting the row
  maximum, gives a rate numerically equal to `1.0`. Clipping scores to
  `[30,30,0]` ties the first two households and the repository returns `0.5`.
- Executed test: `tests/verify/test_verify_micro_model.py:109` (strict xfail).
- Suggested fix: remove the elementwise `[-30,30]` clamp. Subtracting the
  per-row maximum before exponentiation already prevents positive overflow;
  harmless underflow only removes numerically negligible relative mass.

### VMICRO-002 — critical — advertised pooled-mass alpha is not the paper anchor

- Location: `src/povmap/micro_model.py:58-67,151-154`.
- Demonstrated scenario: a shared pool containing a mixed-status household is
  allocated to county universes `[100,900]` with rates `[0.01,0.90]`; target is
  `0.30`. The paper's fixed-population solve gives delta `-2.8906521`, rates
  `[0.0005607,0.3332710]`, and fixed-population mean `0.30`. The documented
  pooled post-shift-mass solve gives delta `-2.3038189`, rates
  `[0.0010078,0.4733766]`, and fixed-population mean `0.4261397`. Maximum county
  error is `0.1401056`, not a microscopic second-order difference.
- Executed test: `tests/verify/test_verify_micro_model.py:138` (strict xfail).
- Suggested fix: remove the pooled-mass solve as an interchangeable convention.
  Solve alpha against
  `sum(pop_c * alpha*r_c/(1-r_c+alpha*r_c))/sum(pop_c) = target`, then rescale
  each county's poor and nonpoor masses together back to its fixed population.

### VMICRO-003 — critical — state normalization changes effective ridge strength

- Location: `src/povmap/micro_model.py:28-33,109-120,303,321-323`.
- Demonstrated scenario: in a two-state fixed-parameter run, the independent
  `DESIGN.md` objective (sum of the two within-state MSEs plus ridge) is
  `0.29960168`; the repository loss is `0.26311338`. The `1/S` factor divides
  only the data term, so it is not a harmless rescaling and makes the effective
  penalty `S * lambda` relative to the specified objective.
- Executed test: `tests/verify/test_verify_micro_model.py:334` (strict xfail).
- Suggested fix: either remove `1/S` from the county loss weights, or divide the
  ridge term by `S` as well and explicitly preserve the intended lambda
  parameterization.

### VMICRO-004 — critical — `tune_lambda` is grouped holdout, not inner LOCO

- Location: `src/povmap/micro_model.py:70-75,415-425,439-465`.
- Demonstrated scenario: with four training states, two sampled inner states,
  and two lambdas, a spy observes two fits total, each trained on only two
  states. Two-fold inner LOCO requires four fits, each trained on the other
  three states. Jointly excluding all sampled states can select a different
  lambda and does not implement the `DESIGN.md` per-fold protocol.
- Executed test: `tests/verify/test_verify_micro_model.py:529` (strict xfail).
- Suggested fix: for each lambda, loop over each selected held state, train on
  every other outer-training state, score that one fold, and average fold
  scores. Align the one-shot/frozen module documentation with the actual
  per-outer-fold design contract.

### MC-001 — minor — full Spearman is incorrectly undefined for two areas

- Location: `src/povmap/metrics.py:30-33`.
- Demonstrated scenario: `pred=[0.1,0.9]`, `actual=[0.2,0.8]`. An independent
  midrank implementation returns `1.0` (SciPy returns approximately `1.0`),
  while `spearman_full` returns `NaN` solely because of its `len < 3` guard.
- Executed test: `tests/verify/test_verify_metrics_core.py:267` (strict xfail).
- Suggested fix: change the guard to `len < 2`; constant rank vectors will
  continue to return `NaN` naturally.

### TARGETING-001 — minor — random county order is not always an `X` person lottery

- Location: false expectation claim at `src/povmap/metrics.py:102-104`; random
  tie ordering and fractional selection at `src/povmap/metrics.py:116-130`.
- Demonstrated scenario: `pred=[0,0,0]`, `actual=[1,0,0]`, populations
  `[80,10,10]`, and `X=0.30`. Exhausting all six county orders gives expected
  recall `0.25`; the specified 200-replicate implementation returns `0.2475`
  at seed 0, not `0.30`. The implementation does match the exhaustive
  county-order law; the claimed interpretation is what fails.
- Executed tests: passing sampler check and strict contract xfail at
  `tests/verify/test_verify_targeting_anchor.py:240,264`.
- Suggested fix: distinguish the `X` individual-lottery reference line from a
  random county-ranking instrument in documentation/results. If a fully tied
  no-information score is intended to realize exactly `X`, allocate the
  remaining budget proportionally across the tied block instead of randomly
  ordering whole counties.

## Passed probes

- Core metrics: 300 seeded MSE/bias/cMSE/MAE cases; 300 tie-heavy Spearman
  cases; every tail size for `n=13..254`; 300 dispersion cases; 300 Gini cases
  plus equal, zero, one-nonzero, `n=2`, and singleton edges. Sample versus
  population SD changes each SD but cancels exactly from their ratio.
- Targeting: 300 independent population-recall cases at absolute tolerance
  `1e-10`; exact cumulative breakpoints; `n=1`; exhaustive area/population tie
  laws; half-up area counts; 300 greedy-ceiling and arithmetic-bound cases.
- Uncertainty: all 1,500 exact `(n,alpha)` conformal index cases for `n=1..500`;
  250 LOCO pools; 300 clipping cases; 12-fold exchangeable coverage in the
  required band; demonstrably independent benchmark draws; vanishing-MOE and
  decreasing-tail behavior; documented undefined-replicate aggregation.
- Anchor/equivalence agreements: target error at most `5.16e-14` across 200
  extreme cases; strict ranks/ties and both recalls invariant for inputs inside
  the clip interval; 220 randomized all-mixed-household fixed-population alpha
  cases agree with the shared anchor.
- Micro agreements: 240 fixed-parameter NumPy rate comparisons at `1e-6`; 240
  row-max invariance cases; 240 state-equal MSE panels; linear and MLP ridge
  scope (weight matrices only); 220 independent full-pool allocation cases;
  universe scaling/nonnegativity; subsample-to-full-pool inference; same-seed
  CPU determinism.

## Open questions

- `src/povmap/metrics.py:39-42,50` resolves an actual-rate tie at the tail-40
  cutoff by stable input order. The paper does not specify a policy. A pure row
  permutation changed the demonstrated rho from `0.1054092553` to
  `-0.7378647874`; decide between stable order, randomized averaging, or
  including the whole boundary tie group.
- `src/povmap/uncertainty.py:105-116` drops undefined (`NaN`) noise replicates
  and returns `NaN` when all are undefined. This matches its docstring and the
  tests, but `DESIGN.md` does not specify the aggregation policy.

## Verification commands

- `UV_CACHE_DIR=/private/tmp/povmap-loco-uv-cache uv run pytest tests/verify -q -rxX`
  -> `53 passed, 9 xfailed`.
- `UV_CACHE_DIR=/private/tmp/povmap-loco-uv-cache uv run pytest tests/test_metrics.py tests/test_uncertainty.py tests/test_micro_model.py -q`
  -> `27 passed`.
- Ruff check and format check on all four new `test_verify_*.py` files pass.
