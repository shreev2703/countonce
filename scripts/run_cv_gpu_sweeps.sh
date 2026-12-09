#!/usr/bin/env bash
# GPU sweeps for R2 -> R3 -> R4 on the Fuji-SfM TRAINING windows (Tree09-11), run one after another
# on the local GPU. Resumable: a step whose output CSV exists is skipped, and every step writes to a
# .partial file that is renamed only when the step finishes. Per-window detections and P/R rows are
# cached under runs/fuji_core/cache, so a rerun after an interruption repeats little work.
#
#   scripts/run_cv_gpu_sweeps.sh                      # foreground
#   setsid nohup scripts/run_cv_gpu_sweeps.sh > runs/cv_sweeps/driver.log 2>&1 &
#   CV_SIDES=east scripts/run_cv_gpu_sweeps.sh        # only the sides whose overview passes
#
# Step A  R2 GDINO-tiny P/R baseline (untiled, thresholds 0.1/0.15/0.2/0.3)
#                                              -> results/detector_pr_fuji_train.csv
# Step B  R3 {GDINO-tiny, GDINO-base, OWLv2} x tile {off, 640, 960} x threshold {0.1, 0.2, 0.3}
#                                              -> results/detector_sweep_fuji_train.csv
#         then freezes configs/fuji_core_tiled.yaml (rule in bench/detector_sweep.py)
# Step C  R4 ghost filter {downweight, drop} x min_expected {1,2,3} x max_views {1,2}, v2 + sync,
#         on the frozen R3 detections      -> results/ghost_sweep_fuji_train.csv
#         then appends the chosen settings to configs/fuji_core_tiled.yaml
#
# To redo a step, move its CSV aside (and configs/fuji_core_tiled.yaml for B or C).
#
# The script refuses to start when a requested side's overview fails the validity gate
# (run_fuji_core.py check-overview): those windows do not contain their tree, so every number
# scored on them would be wrong. The R1 commands printed at the end rebuild the overview.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python
SIDES=${CV_SIDES:-"east west"}
LOG=runs/cv_sweeps
mkdir -p "$LOG" results

print_r1() {
  cat <<'EOF'

R1 (fuji_core_v4 joint rerun) runs separately; it is hours of GPU time. Diagnosis of the v3 west
overview: register_to_gt picked candidate 16 (scale 1.49, was 3.98) by inlier count alone, which
squeezes the west camera path to 0.87 m of the 10.4 m row. All west trees then clamp onto window 0
(training) or 259 (test). Registration now prefers candidates whose camera path passes the gate.
The overview recon is cached, so step 1 only redoes detection lookup and registration.

  PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py overview --sides west --force
  PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py check-overview
  # if both sides pass: set PROTOCOL = "fuji_core_v4" in bench/fuji_core.py and add
  # "fuji_core_v3" to STALE_PROTOCOLS, then re-tune on the training trees and rerun the test trees:
  for s in 0.2 0.3 0.4 0.5; do for k in 0.3 0.5 0.8; do PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py bench --split val --ks 5 10 --assocs v1 v2 --score-threshold $s --merge-k $k --config /nonexistent --budget-min 600 --csv results/fuji_tune4_s${s}_k${k}.csv; done; done
  # refreeze configs/fuji_core.yaml from results/fuji_tune4_*.csv (rule in its header), then:
  PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py bench --split test --ks 3 5 10 20 --assocs v1 v2 sync v3 --budget-min 600
  PYTHONPATH=. .venv/bin/python -m bench.fuji_report && (cd web && npm run sync:results)
  # Rerun this script after the overview rebuild: R2-R4 west rows depend on it, and the per-frame
  # cache keys include the window's overview poses, so stale rows are not reused.
EOF
}

step() { echo "[$(date '+%F %T')] $*"; }

# ---- preflight -----------------------------------------------------------------------------------
$PY -c 'import torch, sys; ok = torch.cuda.is_available(); print("torch", torch.__version__, "cuda", ok, torch.cuda.get_device_name(0) if ok else ""); sys.exit(0 if ok else 1)' \
  || { echo "CUDA is not available in .venv; the sweeps need the GPU" >&2; exit 2; }
# shellcheck disable=SC2086
if ! $PY scripts/run_fuji_core.py check-overview --sides $SIDES; then
  echo "overview validity gate failed for sides: $SIDES" >&2
  echo "rebuild the failing overview first (R1 steps below), or set CV_SIDES to the passing sides" >&2
  print_r1
  exit 3
fi

# ---- Step A: R2 baseline -------------------------------------------------------------------------
A=results/detector_pr_fuji_train.csv
if [ -f "$A" ]; then
  step "A: $A exists, skipping"
else
  step "A: R2 GDINO-tiny P/R baseline -> $A"
  # shellcheck disable=SC2086
  $PY -m bench.detector_pr --detector gdino-tiny --tiling off --thresholds 0.1 0.15 0.2 0.3 \
    --ks 10 --sides $SIDES --out "$A.partial" 2>&1 | tee "$LOG/stepA_detector_pr.log"
  mv "$A.partial" "$A"
fi

# ---- Step B: R3 tiled sweep + freeze -------------------------------------------------------------
B=results/detector_sweep_fuji_train.csv
FROZEN=configs/fuji_core_tiled.yaml
if [ -f "$B" ]; then
  step "B: $B exists, skipping the sweep"
else
  step "B: R3 detector x tiling x threshold sweep -> $B"
  # shellcheck disable=SC2086
  $PY -m bench.detector_sweep --detectors gdino-tiny gdino-base owlv2 --tilings off 640 960 \
    --thresholds 0.1 0.2 0.3 --ks 10 --sides $SIDES --out "$B.partial" --no-freeze \
    2>&1 | tee "$LOG/stepB_detector_sweep.log"
  mv "$B.partial" "$B"
fi
if [ ! -f "$FROZEN" ]; then
  step "B: freezing $FROZEN from $B"
  $PY -m bench.detector_sweep --freeze-only --out "$B" --freeze-to "$FROZEN" \
    2>&1 | tee -a "$LOG/stepB_detector_sweep.log"
fi

# ---- Step C: R4 ghost-filter sweep + freeze ------------------------------------------------------
C=results/ghost_sweep_fuji_train.csv
if [ -f "$C" ]; then
  step "C: $C exists, skipping"
else
  step "C: R4 ghost-filter sweep on the frozen R3 detections -> $C"
  # shellcheck disable=SC2086
  $PY scripts/sweep_ghost_fuji.py --sides $SIDES --config "$FROZEN" --out "$C" \
    2>&1 | tee "$LOG/stepC_ghost_sweep.log"
fi
if ! grep -q "^# --- R4 ghost filter" "$FROZEN"; then
  step "C: freezing the ghost settings into $FROZEN from $C"
  $PY scripts/sweep_ghost_fuji.py --freeze-only --config "$FROZEN" --out "$C" \
    2>&1 | tee -a "$LOG/stepC_ghost_sweep.log"
fi

step "done: $A, $B, $C and $FROZEN"
echo "Next: summarize R2 under 'Detector' and the R4 k=10 train bias in docs/RESULTS_FUJI.md from"
echo "these CSVs, commit configs/fuji_core_tiled.yaml, then R5 (test trees) with the frozen config."
print_r1
