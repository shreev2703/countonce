# Top-1% pass: live checklist (2026-12-12, branch `overnight/20261211`)

Constraint: `tmux v5run` (pre-registered G6 v5 sweep) owns the GPU until it exits, and `chain.sh`
then starts `g7run` (CPU). No GPU work, no `.venv` installs, and **no change to the default
behaviour of any module the v5 chain imports** (each later chain step is a fresh process that
imports the working tree). Every engine change is additive and default-off.

Legend: `[x]` done and committed, `[~]` in progress, `[ ]` open, `[!]` blocked (reason given).

## 1. Audit
- [x] `docs/ARCHITECTURE_AUDIT.md` (weakest link: open-loop geometry under fixed gates; numerical/systems
      flaws; freeze/prune list, nothing deleted)

## 2. Engine + 2026 upgrades (CPU tonight, GPU queued)
- [x] v6 associator: track-anchored pose refinement + noise-calibrated gate + robust (MSAC/Huber)
      track acceptance + noise-calibrated motion flag (`countonce/merge/robust.py`, `v6.py`)
- [x] deterministic CPU tests (pose-noise synthetic, outlier ejection, MLE recovery, invariances)
- [x] `bench/v6_synthetic.py` dev check (5 arms x k x sigma x 3 seeds) -> `results/v6_synthetic/`
- [x] CountGD++ adapter (positive/negative exemplars), CPU-tested with a fake backend
- [x] MapAnything adapter (Apache checkpoint, metric scale), CPU-tested with a fake backend
- [x] pre-registered ablation configs (`configs/ablate_v6_*.yaml`, `bench/ablate_sota.py`, `docs/ABLATIONS_V6.md`)
      + one queued, lock-guarded runner (`scripts/queue_gpu_ablations.sh`, `.venv-sota` via
      `scripts/setup_sota_env.sh`)
- [x] REPORT / paper positioning vs FruitNeRF++, MapAnything, CountGD++, VGGT-Omega; paper §8 synced with
      the committed Synth E4 scores (v4 131%, oracle-geometry 126%, frozen v3 432%)

## 3. Systems
- [x] `fcntl.flock` GPU lock + atomic CSV/JSON writes
- [x] `make doctor`
- [x] gitignored `.claude/settings.local.json` Stop hook (ruff + citations)

## 4. Web (deferred until the `polish/top1-ui` session in `~/countonce-ui` commits and merges)
[!] blocked: that session still had 63 uncommitted `web/` files at 16:50 and was actively editing; owner chose
    to defer `web/`. Deploy prerequisite logged in MORNING_SUMMARY: pin Node >= 22 in `web/package.json`.
- [ ] audit merged proof workbench, hero, sandbox; sync `/benchmark` `/research`
- [ ] Playwright 1440x900 + 390x844, normal + reduced motion; Lighthouse
- [x] `docs/CAPTURE_DAY_RUNBOOK.md` (+ frozen `bench/own_capture.py`), `docs/MORNING_SUMMARY.md` Z-MORNING-5

## 5. Wildcards (only after 1-4 are committed): at most 2, own commits; rest in `docs/archive/NEXT_IDEAS.md`
- [!] not built: section 4 is not complete, so the gate for wildcards is not met. 10 ideas logged in
      `docs/archive/NEXT_IDEAS.md`.
