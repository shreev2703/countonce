#!/usr/bin/env bash
set -euo pipefail

cd ~/countonce

echo "[$(date)] Waiting for tmux session 'gpu-all' to finish..."
while tmux has-session -t gpu-all 2>/dev/null; do
  sleep 60
done

echo "[$(date)] 'gpu-all' finished! Queuing upgraded post-GPU tasks..."

cat << 'TASKS' > /tmp/post_gpu_tasks.md
## Post-GPU Wrap-Up (Auto-Queued After `gpu-all`)
> **STRICT RULES:** Do NOT run `R5` (Fuji test trees) before `R1` (`fuji_core_v4` + west-overview gate) is verified. Do NOT `git push` automatically. Never stage `.claude/`, secrets, or `.partial` files.

- [ ] **P7 — Real FruitNeRF Demo & Full CC BY 4.0 Attribution**: Run `scripts/build_demo.py` on 2–3 real hand-counted FruitNeRF trees (using the fixed `A1` confidence math) and render posters with `web/scripts/render-posters.mjs`. Add explicit CC BY 4.0 attribution (`Lukas Meyer, Andreas Gilson, Ute Schmid, Marc Stamminger — FruitNeRF`, link to `https://meyerls.github.io/fruit_nerf` and CC BY 4.0 license) on every FruitNeRF scene page AND `/about`.
- [ ] **F1 — Pivot A Finding, Per-Tree Breakdown & Map Figure**: Verify 0 errors in `results/pivot_a/sweep.csv` (confirming `sum`, `max`, `median`, `tracking`, `co_v2_vggt`) and `results/pivot_a/oracle_curve.csv`. Compute per-tree and per-seed results (explicitly caveating the 6 synthetic tree sample size), generate the main "where 3D beats Max" map figure, and write the one-sentence finding with exact numbers in `docs/REPORT.md` and `README.md`.
- [ ] **F2 — Fuji R2–R4 Summary & R1 Readiness (NO R5)**: Summarize the completed R2–R4 training-tree CSVs from `run_cv_gpu_sweeps.sh` into `docs/REPORT.md`. Verify the `R1` degenerate west-overview frame gate and document the exact manual commands to run `R1` (`fuji_core_v4`) first and `R5` (test trees, once) only after `R1` passes.
- [ ] **F3 — Vercel Production Readiness & Honest Labels**: Wire verified post-GPU Pivot A numbers into `web/` (Home, `/research`, `/benchmark`), keeping Fuji labeled "Pre-fix / rerun in progress" until `R1` → `R5` completes. Confirm `/new` displays a clear "coming soon" state while no GPU worker is deployed, and configure/document `COUNTONCE_PUBLIC_URL` so OG/share-preview images work on production.
- [ ] **F4 — Public-Repo Safety Audit (Pre-Push Gate)**: Run a secrets scan (`git grep -iE "token|secret|api[_-]?key"` and `gitleaks detect` if installed), verify zero Fuji images or per-apple ground truth exist in `results/`, `web/public/`, or `docs/assets/`, confirm `git ls-files .claude` is empty, and run `pytest -m "not slow and not gpu"` + `cd web && npm run build`. Save the pass/fail report to `docs/PRE_PUSH_AUDIT.md`.
- [ ] **F5 — Professor 1-Page Summary & Morning Briefing**: Write a crisp 1-page summary in `docs/ONE_PAGER.md` (problem, method, one-sentence finding + main figure reference, honest limits, live demo placeholder) ready for a faculty meeting. Commit all clean artifacts locally and write `docs/MORNING_SUMMARY.md` with the exact `git push` and Vercel deploy steps.

TASKS

cat /tmp/post_gpu_tasks.md TASKS_OVERNIGHT.md > /tmp/TASKS_MERGED.md && mv /tmp/TASKS_MERGED.md TASKS_OVERNIGHT.md

echo "[$(date)] Starting overnight orchestrator..."
MAX_TASKS_PER_RUN=8 MAX_AUDITS=0 MAX_USAGE_PCT=99 WAIT_ON_LIMIT=1 bash scripts/overnight_orchestrator.sh
