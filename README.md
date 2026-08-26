# povmap-loco

Leave-one-state-out (LOCO) test of microlevel poverty-map transfer: does
transferring P(household composition | satellite features) — reweighting the
country's own survey microdata into small areas — beat transferring
P(poverty rate | satellite features) directly, on the exact evaluation stack
of the World Bank working paper "Toward a Granular and Comparable Global
Poverty Map" (Garcia Rojas, Nguyen & Lakner, preliminary 2026-07-31)?

US analog: states = countries, counties = areas, SAIPE = the official SAE
maps (validation only for a held-out state), CPS ASEC = the national survey,
ACS 1-year state rate = the published headcount anchor.

**Results: [results/WRITEUP.md](results/WRITEUP.md)** — information ladder,
rank and dispersion panels, SAIPE-noise ceilings, conformal coverage, and
the limitations that bound all of it. Design: [DESIGN.md](DESIGN.md);
benchmarked metric definitions: [NOTES/paper_notes.md](NOTES/paper_notes.md).

This is an exploratory prototype. The US analog differs from the paper's
Sub-Saharan Africa setting in ways the writeup lists, and the benchmarked
paper is a preliminary draft whose numbers may move — read side-by-side
tables as context, not a horse race.

```bash
uv sync
uv run python scripts/run_priority.py results/run3   # recompute all 48 folds
uv run pytest
```

The run works entirely from the committed `data/processed/` parquets; the
`fetch()` steps in `src/povmap/data/` are needed only to rebuild those from
raw rasters. MIT license for the code; committed data derives from public
sources, each documented with its terms in `data/notes/`.
