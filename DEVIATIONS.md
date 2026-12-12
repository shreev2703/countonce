
## E2 (2026-12-12): stale e2e assertions updated, no tests removed
All four failures were stale assertions, not product bugs; each follows an intentional copy or markup change. `info-pages.spec.ts` expected the how-it-works link to `/demo/tiny`, but the page links the first exported demo scene (`fruitnerf-tree-NN`), so it now matches that pattern. `pivot-research.spec.ts` (home) expected the full `finding.json` text, but B13's landing page shows only its first sentence (the full text stays on `/research`, still asserted in full), and B16's `next/image` URL-encodes the poster path, so the `src` regex accepts `%2F`.

## 2026-12-12: E4 SparseCount-Synth test run (protocol notes)
- **k.** Synth scenes have 6 views, so k is {3, 5, 6} (not {3, 5, 10, 20}); the leaderboard headline is k=5 and FruitNeRF rows are re-read at k=5 so one submission covers all 79 test scenes. The earlier FruitNeRF-only k=10 rows are replaced in `bench/sparsecount/submissions/` (numbers stay in `results/pivot_a_v4/sweep.csv`).
- **Threshold.** The val-only grid optimum is 0.05, the GroundingDINO floor (the grid edge; lower values do not exist in the cache). Frozen as is.
- **Dedup filter (amendment, committed before the test CSV was read).** The first launch showed `near-duplicate filter kept 1 of 3 frames` for CountOnce runs at the default `dedup_threshold` 0.02 on 96 px renders; that run was killed and its partial output deleted before any count was inspected. `dedup_threshold: 0` is added to the frozen config for all CountOnce arms.
- **v4 setting.** One fixed setting (modal FruitNeRF LOSO fold), `static_check: warn`.
- **Known-camera arm.** Oracle: rendered cameras and exact depth through the `fixture` backbone; Synth only; labelled `-knowncam`, never mixed with VGGT rows.

## 2026-12-12: E5 left pending (no comparison run)
E5 asks for incremental vs batch v4 on three real trees. The GPU was held by E4, nothing is cached for it and VGGT has no CPU path, so no CSV was produced and the task is `[!]`, not `[x]`. Added `bench/incremental_vs_batch.py` (+ a busy-GPU test) only. Details and hypotheses in `docs/GATES.md`.
