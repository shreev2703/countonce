# Top-1% pass: live checklist (2026-12-12, branch `overnight/20261211`)

Constraint: `tmux v5run` (pre-registered G6 v5 sweep) owns the GPU until it exits, and `chain.sh`
then starts `g7run` (CPU). No GPU work, no `.venv` installs, and **no change to the default
behaviour of any module the v5 chain imports** (each later chain step is a fresh process that
imports the working tree). Every engine change is additive and default-off.

Legend: `[x]` done and committed, `[~]` in progress, `[ ]` open, `[!]` blocked (reason given).

## 1. Audit
- [ ] `docs/ARCHITECTURE_AUDIT.md` (weakest link, numerical/systems flaws, freeze/prune list)

## 2. Engine + 2026 upgrades (CPU tonight, GPU queued)
- [~] v6 associator: track-anchored pose refinement + noise-calibrated gate + robust (MSAC/Huber)
      track acceptance + noise-calibrated motion flag (`countonce/merge/robust.py`, `v6.py`)
- [ ] deterministic CPU tests (pose-noise synthetic, outlier ejection, MLE recovery, invariances)
- [ ] CountGD++ adapter (positive/negative exemplars), CPU-tested with a fake backend
- [ ] MapAnything adapter (Apache checkpoint, metric scale), CPU-tested with a fake backend
- [ ] pre-registered ablation configs + one queued, lock-guarded GPU runner
- [ ] REPORT / paper positioning vs FruitNeRF++, MapAnything, CountGD++, VGGT-Omega

## 3. Systems
- [ ] `fcntl.flock` GPU lock + atomic CSV/JSON writes
- [ ] `make doctor`
- [ ] gitignored `.claude/settings.local.json` Stop hook (ruff + citations)

## 4. Web (deferred until the `polish/top1-ui` session in `~/countonce-ui` commits and merges)
- [ ] audit merged proof workbench, hero, sandbox; sync `/benchmark` `/research`
- [ ] Playwright 1440x900 + 390x844, normal + reduced motion; Lighthouse
- [ ] `docs/CAPTURE_DAY_RUNBOOK.md`, `docs/MORNING_SUMMARY.md` final status

## 5. Wildcards (only after 1-4 are committed): at most 2, own commits; rest in `docs/NEXT_IDEAS.md`
