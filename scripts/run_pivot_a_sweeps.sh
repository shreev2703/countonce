#!/usr/bin/env bash
# Pivot A controlled sweep (P5): k in {3,5,10,20} on the FruitNeRF synthetic + real scenes for
# CountOnce v2, Max, Sum, Median and Tracking, then the P4 oracle-degradation grid. Per-scene wall
# clock seconds go to results/pivot_a/sweep_wall_clock.csv.
#
#   scripts/run_pivot_a_sweeps.sh --dry-run        # print the plan, touch nothing
#   setsid nohup scripts/run_pivot_a_sweeps.sh > runs/pivot_a/driver.log 2>&1 &   # detached
#
# Resumable and atomic: the sweep writes results/pivot_a/sweep.csv.partial (finished jobs are
# skipped on rerun) and renames it only when complete; a stage whose final CSV exists is skipped.
# To redo a stage, move its CSV aside. Extra arguments go to bench.pivot_a (--stage, --out-dir).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=${PY:-.venv/bin/python}
DATA=${FRUITNERF_DATA:-data/fruitnerf}

case " $* " in
  *" --dry-run "*) exec "$PY" -m bench.pivot_a "$@" ;;
esac

mkdir -p runs/pivot_a results/pivot_a
"$PY" -c 'import torch, sys; ok = torch.cuda.is_available(); print("cuda", ok); sys.exit(0 if ok else 1)' \
  || { echo "CUDA is not available in $PY; the sweep needs the GPU" >&2; exit 2; }
[ -n "$(ls -A "$DATA" 2>/dev/null)" ] \
  || { echo "$DATA is missing or empty (docs/GATES.md R7)" >&2; exit 2; }
exec "$PY" -m bench.pivot_a --data-root "$DATA" "$@"
