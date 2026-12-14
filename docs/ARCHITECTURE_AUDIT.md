# Architecture audit (2026-12-12)

A senior-engineer read of the real code on `overnight/20261211`: what is solid, the single weakest link, the
numerical and systems flaws, and what to freeze or prune. Every claim names a file. Related:
[V4_K20_DIAGNOSIS](V4_K20_DIAGNOSIS.md), [ABLATIONS_V6](ABLATIONS_V6.md), [TOP1_PROGRESS](archive/TOP1_PROGRESS.md).

## Verdict in one paragraph

The research core is better engineered than most prototypes: typed stage interfaces (`Detector`, `ReconMethod`,
`Associator`), content-addressed stage caches with atomic writes, resumable sweeps keyed by a hash of the method
config, pre-registered decision rules, a claims audit, and about 1,300 tests. The weakness is not code quality. It is
that **geometry runs open loop**: feed-forward cameras are treated as exact, and every downstream decision is a
fixed threshold in a pose-error regime the code never measures. Around that core sit too many surfaces (CLI,
FastAPI, MCP, jobs DB, PWA, Vercel site) for a project whose engine does not yet pass its own gate, and a
documentation layer that has grown into several competing sources of truth.

## 1. The single weakest link: open-loop geometry under fixed thresholds

`countonce/merge/triangulate.py` (v4) takes VGGT's cameras as ground truth and makes three hard decisions in
box-size units with constants fixed before any real-data look: the epipolar gate (`epi_thr`), the track
reprojection check (`reproj_thr 0.5`, applied as the **maximum** error over every box, `_triangulate` line 208), and
the motion flag (`moving_resid 0.3`). VGGT's cameras carry 2.4 deg rotation and 0.35 m centre error on the apple tree
(docs/K20_DIAGNOSIS.md, scene about 2.9 m). A 0.051 m fruit spans about 1 deg at that scale, so the pose error is
larger than an object. (For v2 the same diagnosis found depth, not pose, dominant; v4 does not use depth to match,
which is why pose becomes its binding error.) Nothing in the pipeline measures it, so:

- a union of true matches is refused as soon as any one of up to 20 boxes lands past the gate: 75% of unions refused
  at k=20, 90% of duplicates are fragmented tracks (docs/V4_K20_DIAGNOSIS.md). More photos make it worse, which is
  the opposite of what the method promises;
- the A4 motion flag fired on pose noise and refused 403 of 583 static runs before the G6 fix
  (docs/DEVIATIONS.md "G6"). The fix (`countonce/warnings.py` `moving_scene_check`) made refusal conditional on a
  noise floor, but the floor is still just measured, not removed;
- v5's trim (drop the worst 25% of boxes) is a constant-fraction patch on the same open loop.

**Fix built tonight (CPU-tested, not yet run on real data):** `countonce/merge/v6.py` closes the loop. It refines each
camera from confident 3+-view tracks (robust bundle adjustment, `robust.refine_poses`), fits the remaining per-view
noise with a truncated-Rayleigh MLE and sets the gate to a false-refusal rate (`robust.rayleigh_sigma_mle`,
`rayleigh_quantile`), judges tracks by MSAC consensus instead of their worst box (`robust.msac_triangulate`), and
flags motion only when the refined scene makes it identifiable. On the synthetic rig (`results/v6_synthetic/summary.csv`) it removes
80-86% of v4's duplicates at 1 deg but only 21-45% at 2.4 deg, VGGT's measured level, where the count still grows
with k; the camera refinement carries almost all of the gain. It is a candidate, not a solution. The pre-registered FruitNeRF LOSO run decides (docs/ABLATIONS_V6.md).

Second-ranked error source, by evidence rather than architecture: the **detector**. On the same 70 SparseCount-Synth
test scenes, true cameras and depth lower v4 from 140.1% to 125.6% (v2: 224.5% to 129.8%), so geometry is a real
error source there too, but even with true geometry v4 stays above Max (97.3%) and Median (79.5%) (`bench/sparsecount/submissions/synth_only_pooled.csv`);
GroundingDINO's best val box F1 is 0.32 (`configs/sparsecount/detector_frozen.yaml`). No association change is
likely to pass G-A part 2 until the detector improves; CountGD++ is wired for exactly that (`countonce/detect/countgdpp.py`). The G7 "oracle detections remove 27-31
of 28-32 MAE" figure is a **2-scene smoke run**, not a result; the full `g7run` decides.

## 2. Numerical flaws

| flaw | where | consequence | status |
|---|---|---|---|
| Max-over-boxes veto | `triangulate.py` `_triangulate` | one noisy box splits a track; worse with k | v6 MSAC (candidate) |
| Noise floor = median of a **truncated** sample | `warnings.py` `scene_noise_floor` | tracks are only accepted below 0.5, so the median is biased low and the "motion is identifiable" test is optimistic | v6 uses the truncated MLE with the triangulation's degrees of freedom (`robust.dof_factor`); tested: median underestimates by >15%, MLE within 3% (`tests/test_v6_robust.py`) |
| Gates scaled with the sensitivity `k` | `pipeline._make_associator` | `epi_thr` and `merge_radius` move with the interval grid's k, so the reported range mixes association settings with uncertainty | documented; keep, but label intervals "settings sensitivity", not uncertainty |
| MAPE with tiny ground truth | `bench/metrics.py` | one fruit off on a 3-object scene is 33%; zero-target scenes are NaN and must go to the FP metrics | handled (NaN + FP metrics); report MAE alongside |
| 9-scene bootstrap CIs | REPORT / GATES | scene-level resampling of 9 trees gives wide, unstable CIs; LOSO picks a cell on 8 scenes | stated in REPORT; capture day (H1) is the only fix |
| Appearance similarity in Python loops | `triangulate.py` `_match_pair` lines 329-339 | O(n_a x n_b) Python per view pair; k=20 association is 7 s per run and v6 multiplies passes | vectorise (one normalised matmul) after v5 exits |

## 3. Systems flaws

| flaw | evidence | fix |
|---|---|---|
| Long sweeps import the live working tree | each `tmux v5run` step is a new process; any edit to `countonce/` changes later steps of a pre-registered run | tonight: additive, default-off changes only, chain imports smoke-tested per commit. **Going forward: run long sweeps from a detached worktree at a fixed commit** (`git worktree add ../countonce-run-$(git rev-parse --short HEAD) HEAD`) so code and provenance are frozen |
| No GPU mutual exclusion | "do not start a second GPU job" lived in prose (GATES); two jobs on an 8 GB card OOM or corrupt timings | `countonce/gpu_lock.py`: `fcntl.flock`, shared by all worktrees, kernel-released, `run --wait --after-tmux` |
| Two sweeps could share one CSV | `bench/runner.run_jobs` appended without a writer lock | `countonce/io_atomic.exclusive_writer` + per-row fsync; tested with a second writer |
| Non-atomic result files | `export/writers.py` wrote `result.json` in place | atomic temp + fsync + replace |
| Global monkeypatching | `bench/sc3_loso.py:60` `setattr(pl, "k_grid", ...)` disables intervals process-wide | add an explicit `intervals: off` config field after v5; remove the setattr |
| `select` drops the pre-registration text | `bench/sc3_loso.select` rewrites the YAML with `safe_dump` | git history keeps it; write `folds` to a sidecar file instead |
| Test guard was slow and blind to live runs | `tests/conftest.py` rglob of 146 GB per session (43 s) and v5 had no `.running` marker | os.scandir walk that prunes live subtrees (4 s); markers added for v5 |
| `results/` has no retention | 146 GB, 76k files; every sweep row renders overlay PNGs | make overlays opt-in for sweeps; set the cache TTL (`DetectionCache.ttl_s` exists, unused) |
| Two classes named `Recon` | `countonce/types.Recon` (dense, pipeline) vs `countonce/recon/result.Recon` (backbone output) | rename the latter `BackboneRecon` after v5 |
| `Config` is a 90-field flat object | `countonce/config.py`; v6 reuses the `v4_*` knobs | per-associator sub-models (discriminated union on `assoc`) after v5 |
| v6 duplicates v4's detection preparation | `v6._prepare` mirrors `V4Associator.associate` | deliberate while v5 imports `triangulate.py`; fold into one `_prepare` after v5 |

Caches were checked and are fine: content-addressed keys, atomic replace in `storage/local.py`, so concurrent sweeps
waste work but cannot corrupt an entry.

## 4. Freeze, prune, keep

**Freeze (no new features until G-A part 1 passes):** `app/`, `mcp/`, `countonce/api/`, `countonce/jobs/`, the PWA
and collections. They are tested and documented; growing them adds surface without moving the gate.

**Prune (owner decision; nothing deleted tonight):**
- `./jobs.db` (untracked, 120 KB, Dec 11): created because `countonce/cli.py` defaults `--db` to `Path("jobs.db")`
  in the current directory. Delete it, and default to a state dir (`runs/jobs.db`).
- `docs/design-refs/qa-2026-12-11/` and `qa-2026-12-12/` (90 tracked PNGs; `docs/design-refs` is 49 MB of a 134 MB
  `.git`): superseded by `top1-2026-12-12/after/`. `git rm -r` them (history keeps them). **Done in `e6b593c`:** the old QA folders were removed from the tree; only `docs/design-refs/master-2026-12-13/` and seven reference PNGs remain (13 MB). The blobs are still in history; see `docs/PUBLIC_RELEASE_CHECKLIST.md`.
- `docs/UI_BRIEF.md` drift: it exists only uncommitted in `~/countonce-ui/docs/`, while `docs/archive/TOP_1_PERCENT_ROADMAP.md`
  §3 is the committed source. Treat the roadmap as canonical and delete the copy.
- `TASKS_LANE_A.md`, `TASKS_LANE_B.md`: stale per MORNING_SUMMARY ("still show some of these unticked"). Move to
  `docs/archive/`.
- `docs/MORNING_SUMMARY.md` stacks five refreshes; keep the latest and move the rest to `docs/archive/`.
- `build/` (setuptools artefact, untracked) and `site/` (legacy static page; `web/` replaced it).

**Keep and lean on:** the stage interfaces, the caches, `bench/runner.py`'s resumable keyed rows, the pre-registration
habit, `scripts/audit_claims.py` and `tests/test_paper_citations.py`, and the honest negative results. They are what
make this read as research rather than a demo.

## 5. What would make it read as a senior system

1. One source of truth for status: `docs/STATUS.md` generated from the committed CSVs, with GATES as an append-only
   log, not a second status page.
2. Long runs from frozen worktrees, with the GPU lock and per-run provenance (commit, config hash, lock holder) in each
   CSV row.
3. Closed-loop geometry (v6 or its successor) with the measured pose noise surfaced in `result.json` and the UI, so a
   user sees *why* a count is uncertain.
4. Run `make doctor` at the start of every session and the Stop hook (`.claude/settings.local.json`) at the end.
