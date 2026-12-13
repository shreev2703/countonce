#!/usr/bin/env bash
# Pre-registered GPU ablations, strictly one at a time, each under the shared GPU lock
# (docs/ABLATIONS_V6.md). Waits for the pre-lock jobs first: tmux `v5run`, then `g7run` (which
# chain.sh starts after v5run). Resumable: finished steps are skipped via the DONE lines in the log.
#
#   tmux new-session -d -s gpuq 'bash scripts/queue_gpu_ablations.sh'    # or: make gpu-ablations
#   tail -f logs/gpu_ablations.log ; .venv/bin/python -m countonce.gpu_lock status
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
LOG=logs/gpu_ablations.log
PY=.venv/bin/python
SOTA=.venv-sota/bin/python
note() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# 1. Wait for the jobs that predate the lock (tmux has-session: a process-name match would
#    also match this script's own command line).
while tmux has-session -t v5run 2>/dev/null; do sleep 120; done
note "v5run is gone; giving chain.sh 5 min to start g7run"
sleep 300
while tmux has-session -t g7run 2>/dev/null; do sleep 120; done
note "g7run is gone; starting the queue"

# step NAME CMD...: run CMD under the GPU lock unless NAME is already DONE.
step() {
  local name=$1; shift
  if grep -qx "DONE $name" "$LOG" 2>/dev/null; then note "skip $name (done)"; return 0; fi
  note "START $name"
  $PY -m countonce.gpu_lock run --wait --label "$name" -- "$@" >> "$LOG" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "DONE $name" >> "$LOG"; else note "FAIL $name rc=$rc"; fi
  return $rc
}
v6_arm() {  # the v5 commands for one v6 arm, in one locked bash chain
  # `v4_loso select` writes the chosen folds back into --config with yaml.safe_dump, which drops the
  # comments; it therefore works on a copy, and the committed pre-registration stays byte-identical.
  local arm=$1 cfg=results/ablate_v6_$1/config.yaml
  mkdir -p "results/ablate_v6_$arm"
  [ -f "$cfg" ] || cp "configs/ablate_v6_$arm.yaml" "$cfg"
  step "v6_$arm" bash -c "set -e
    $PY -m bench.v4_loso run --config $cfg --out results/ablate_v6_$arm
    $PY -m bench.v4_loso select --config $cfg --out results/ablate_v6_$arm
    $PY -m bench.pivot_a_v4 run --config $cfg --out results/pivot_a_v6_$arm
    $PY -m bench.pivot_a_v4 merge --config $cfg --out results/pivot_a_v6_$arm
    $PY -m bench.pivot_a_v4_report --sweep results/pivot_a_v6_$arm/sweep.csv --out-dir results/pivot_a_v6_$arm --fig docs/assets/pivot_a_v6_$arm.png
    $PY -m bench.v4_k20_decompose --runs results/pivot_a_v6_$arm/v6_${arm}_runs.csv --out results/v6_k20_diagnosis_$arm"
}

# 2. SOTA smoke test (first real forward pass); the SOTA ablations need it to pass.
SOTA_OK=0
if [ -x "$SOTA" ]; then
  step sota_smoke "$SOTA" -m bench.ablate_sota smoke && SOTA_OK=1
else
  note "SKIP SOTA ablations: .venv-sota missing (bash scripts/setup_sota_env.sh)"
fi

# 3. Primary v6 candidate (about 20 h), then the SOTA ablations, then the single-switch arms.
v6_arm full
if [ $SOTA_OK = 1 ]; then
  step countgdpp_pr "$SOTA" -m bench.ablate_sota countgdpp-pr --split val \
    && step countgdpp_count "$SOTA" -m bench.ablate_sota countgdpp-count --split val
  step mapanything "$SOTA" -m bench.ablate_sota mapanything
fi
for arm in refine msac noisegate; do v6_arm "$arm"; done
note "QUEUE_DONE"
