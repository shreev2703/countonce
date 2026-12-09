# CountOnce roadmap: getting to the top 1%

The full human + agent checklist. `TASKS_OVERNIGHT.md` holds only the autonomous, code-executable
subset; everything here that needs a person (captures, writing, talks, interviews, reviews) stays
here and is never queued for the overnight runner. Master spec: [`PLAN.md`](PLAN.md). Gate
decisions: [`GATES.md`](GATES.md).

Tiers: **Must** (the project is not done without it), **Should** (expected of a top project),
**Stretch** (only once Must and Should are in).

## What "top 1%" means here

1. **A real claim backed by evidence.** One testable hypothesis, measured on frozen splits, with
   tree-level confidence intervals, and every number traceable to a results CSV.
2. **A 30-second live demo.** Real scenes (and video), not only synthetic spheres, that a
   stranger understands without explanation.
3. **Full ownership of the room.** A write-up, a talk, and the ability to defend every design
   choice in an interview without notes.

## A. Research (Must)

- [ ] **A1** Morning review of the overnight results: read the CSVs and `docs/GATES.md`, confirm or
  reject each claim before anything new starts.
- [ ] **A2** Written hypothesis: one testable sentence in `docs/RELATED_WORK.md` stating what 3D
  association buys over 2D baselines, and under which conditions.
- [ ] **A3** Single-factor ablation table: detector x tiling x ghost filter x associator, one
  factor changed at a time.
- [ ] **A4** Error-vs-photos curve on 3 datasets: Fuji-SfM, FruitNeRF, and own captures.
- [ ] **A5** Runtime table vs FruitNeRF on a stated GPU class (seconds per scene vs published
  training time).
- [ ] **A6** Zero-target benchmark: empty scenes, measuring false positives.
- [ ] **A7** Labelled failure gallery: ~10 examples (missed / duplicate / false positive / bad
  geometry), with no raw Fuji-SfM images published.
- [ ] **A8** Statistical hygiene: tree-level paired bootstrap CIs, frozen splits, and every claim
  backed by a CSV.

## B. Data

- [ ] **B1 (Must)** Capture day: 20–30 static scenes plus 3+ empty scenes; per scene a 30–60 s
  video and ~20 stills; every scene hand-counted twice.
- [ ] **B2 (Must)** `scripts/ingest_captures.py` with frozen train/val/test splits.
- [ ] **B3 (Should)** Release the captures on Zenodo under CC BY 4.0 with a DOI (faces avoided,
  EXIF stripped).
- [ ] **B4 (Should)** Video keyframe benchmark.
- [ ] **B5 (Stretch)** A second fruit domain from SLO / Cal Poly orchards.

## C. Model upgrades (Should / Stretch)

- [ ] **C1 (Should)** SAM2 mask lifting, only if duplicates are the dominant error source.
- [ ] **C2 (Should)** Exemplar prompting (OWLv2 image-guided or CountGD).
- [ ] **C3 (Stretch)** Kubric/BlenderProc synthetic training for v3, or cut v3.
- [ ] **C4 (Should)** Calibrated confidence intervals (needs 15+ real scenes).
- [ ] **C5 (Should)** VLM baseline comparison.
- [ ] **C6 (Stretch)** VGGT photo-order ensembling.
- [ ] **C7 (Stretch)** Small-set detector fine-tuning ceiling.

## D. Product (Should, GATED behind G3)

Nothing in this section starts until G3 (CountOnce beats the 2D baselines on held-out trees) is
marked met in `docs/GATES.md`.

- [ ] **D1** 5–20 s video walkaround upload on Modal L4, with live stage progress.
- [ ] **D2** Interactive "2D sum vs 3D count" toggle on real scenes.
- [ ] **D3** Click an object to see every photo it appears in.
- [ ] **D4** Live correction loop ("Not an apple" / "Missed one").
- [ ] **D5** Phone-first capture coaching.
- [ ] **D6** Open Graph 3D poster share cards.
- [ ] **D7** CSV / PLY / per-object exports.
- [ ] **D8** Time-lapse diff between visits.
- [ ] **D9** `pip install countonce` CLI.

## E. Engineering quality (Must)

- [ ] **E1** Untrack `CLAUDE.md` and agent files; green GitHub Actions CI badge.
- [ ] **E2** Golden regression test in CI.
- [ ] **E3** `make reproduce-fuji` and `make reproduce-fruitnerf`.
- [ ] **E4** Vercel + Modal + DB deploy; `/status` shows worker health and an honest cold-start
  note.
- [ ] **E5** Cost guardrails: frame and resolution caps, a daily Modal cap, a queue limit.
- [ ] **E6** Per-stage timings and observability.
- [ ] **E7** Privacy: face blur on upload and a retention policy.
- [ ] **E8** Half-precision / batching speed profiling.

## F. Proof and visibility (Must)

- [ ] **F1** 6–8 page arXiv `cs.CV` report, reviewed by a professor.
- [ ] **F2** Submission to a CVPR / ICCV / WACV agricultural-vision workshop.
- [ ] **F3** 2-minute demo video.
- [ ] **F4** README as a landing page: toggle GIF, the money figure, one command, live link, DOI.
- [ ] **F5** Blog post: the negative result first, then the positive one.
- [ ] **F6** LinkedIn post and a Cal Poly CS+AI showcase or talk.
- [ ] **F7** 3–5 interviews with agtech / orchard users.

## G. Ownership (Must)

- [ ] **G1** Explain VGGT, reprojection matching, the ghost filter, and photo-order sensitivity
  from memory.
- [ ] **G2** Written answers to the 10 hardest interview questions.
- [ ] **G3** The top 3 design mistakes, and what was learned from each.
- [ ] **G4** Hand-implement one core component without AI.

Note: G3 here is the ownership item; the benchmark gate "G3" used in section D and in
`docs/GATES.md` is the evaluation gate.

## Suggested weekly order

- **Tomorrow:** A1 morning review of the overnight queue; decide what the R1/R5 numbers support.
- **Week 1:** A2 hypothesis, B1 capture day, B2 ingest; E1–E3 land via the overnight queue.
- **Week 2:** A3 ablations, A4 three-dataset curve, A5 runtime table, A6 empty scenes, A8 audit;
  C1 or C2 only if the ablations point there.
- **Week 3:** A7 failure gallery, F1 report draft, F3 demo video, F4 README; G1–G4 practice.
- **Week 4:** Professor review of F1, F2 submission, F5 blog, F6 showcase, F7 interviews.
- **After:** D-section product work (only once G3 is met), B3 data release, Stretch items.

## Hard "don't add these" guardrails

- No new subsystems (auth, payments, mobile app) before D1 ships.
- No model swaps before the single-factor ablation table (A3) exists.
- Zero claims without a backing CSV.
- No further UI polish beyond adding real scenes; the light theme in `docs/design-refs/` is locked.
