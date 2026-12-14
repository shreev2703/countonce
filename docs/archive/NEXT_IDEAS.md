# Next ideas (logged, not built)

Bounded wildcard list from the top-1% pass (2026-12-12). None is pre-registered or run; each needs its own
pre-registration before any real-data look. Related: [ARCHITECTURE_AUDIT](../ARCHITECTURE_AUDIT.md)),
[ABLATIONS_V6](../ABLATIONS_V6.md)), [TOP_1_PERCENT_ROADMAP](TOP_1_PERCENT_ROADMAP.md).

## Engine
1. **Correspondence-free pose refinement.** v6's coarse refinement round fits on tracks that are only about half
   pure at 2.4 deg (synthetic probe), so rotation and translation errors stay confounded. Refine cameras from
   VGGT's dense point maps first (pairwise ICP or a global rotation average over the predicted relative poses),
   then associate. Test on the same synthetic rig before any FruitNeRF run.
2. **Persist the calibration.** Write `V6Associator.last_calibration` (noise floor, per-view sigma, rotation
   corrections) into `result.json` and show it in the viewer as "camera uncertainty". Blocked until v5 exits
   (schema change in a module the chain imports).
3. **k stopping rule** (roadmap #3): stop adding photos once the refined noise floor stops falling. CPU only, uses
   the committed v4/v6 runs.
4. **Vectorise `_match_pair` appearance similarity** in `triangulate.py` (one normalised matmul per view pair).
   Pure speed; needs a bit-identical regression test against v4's committed runs.
5. **Fold `V6Associator._prepare` into v4** once v5 is committed, removing the duplicate detection preparation.

## Systems
6. **Frozen-worktree sweeps.** A `make sweep CONFIG=...` target that runs from `git worktree add` at the current
   commit under the GPU lock, so long runs never import a moving working tree.
7. **Per-row provenance.** Add commit, config hash and lock holder to every sweep CSV row (`bench/runner.py`
   COLUMNS is append-only, so this is backward compatible).
8. **Results retention.** Opt-in overlay PNGs for sweeps and a TTL on the shared stage cache (146 GB today).

## Product / web (after the UI session merges)
9. **"Why this count" panel** that shows the measured camera noise and the refused unions behind a duplicate
   (needs idea 2).
10. **Capture-day mode** in the PWA that walks through `docs/CAPTURE_DAY_RUNBOOK.md` (hand count before reveal).
