"""Full LOCO run, diverse states first so partial results land early.

Detach-safe: per-fold checkpointing in povmap.loco.run_all means restarts
skip finished folds. Usage: uv run python scripts/run_priority.py [out_dir]
(default results/run2 — run1 predates the verification fixes and is kept
only as the v1 record).
"""

import sys
from pathlib import Path

from povmap.loco import build_dataset, run_all
from povmap.paths import RESULTS

PRIORITY = ["28", "35", "48", "06", "54", "36", "19", "08"]
# MS, NM, TX, CA, WV, NY, IA, CO — poverty levels, geographies, county counts.

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "run2"
    ds = build_dataset()
    rest = [s for s in ds.states if s not in PRIORITY]
    run_all(states=PRIORITY + rest, out_dir=out, cfg={"hh_subsample": 25000})
