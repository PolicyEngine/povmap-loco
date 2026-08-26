# povmap-loco — agent guide

**EXPLORATORY.** This repo benchmarks a research idea against a
preliminary World Bank working paper ("Toward a Granular and Comparable Global
Poverty Map", Garcia Rojas, Nguyen, Lakner, 2026-07-31, marked "do not cite").
Published as exploratory research (2026-08-26). Keep every claim
within the caveats in results/WRITEUP.md; side-by-side numbers are context,
not a horse race with the paper.

## Ground rules

- Read `DESIGN.md` before touching models or data. `NOTES/paper_notes.md` holds
  the exact metric definitions from the paper's Section 2.6 — metric code must
  match those definitions, not your memory of them.
- **Leakage discipline (critical):** for a held-out state, SAIPE and ACS county
  values are VALIDATION ONLY. They must never enter training, standardization,
  imputation, hyperparameter tuning, or raking for that fold. State-level
  margins (ACS 1-year state poverty rate, state population) are the only
  held-out-state survey inputs allowed at inference.
- All Python through `uv run` (e.g. `uv run pytest`, `uv run python ...`).
- Tests: pytest. Every data module and metric ships with tests.
- `data/raw/` is gitignored (multi-GB rasters). `data/processed/` parquet
  outputs are committed. Every source gets a note in `data/notes/<source>.md`
  with URL, vintage, license, and processing caveats.
- Public repo: github.com/PolicyEngine/povmap-loco. Push only committed,
  test-green states. NOTES/STATE.md and the PROGRESS.md files are local
  session state — gitignored, never published.
