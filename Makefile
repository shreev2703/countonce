# Thin targets over the rerunnable synthetic-data DAG (stamps decide what actually reruns).
PYTHON ?= $(shell test -x .venv/bin/python && echo .venv/bin/python || command -v python3 || command -v python)
DAG_CONFIG ?= configs/dag.yaml
CLI = countonce dag

.PHONY: reproduce-pivot-a reproduce-k20 reproduce-sparsecount reproduce-cpu reproduce-fuji reproduce-fruitnerf sync-results fuji-data-check fruitnerf-data-check dvc-yaml dvc-check paper site dag dag-status dag-force recipe validate episodes train evaluate lint test doctor gpu-ablations

dag:
	$(CLI) run --config $(DAG_CONFIG)

dag-status:
	$(CLI) status --config $(DAG_CONFIG)

dag-force:
	$(CLI) run --config $(DAG_CONFIG) --force

recipe validate episodes train evaluate:
	$(CLI) run --config $(DAG_CONFIG) --from $@

lint:
	$(PYTHON) -m ruff check .

# Filtered on purpose: an unfiltered run can OOM WSL2 (.claude/hooks/guard_pytest.py).
test:
	$(PYTHON) -m pytest -m "not slow and not gpu" -q

# Read-only health check: venv, numpy 2 + pyarrow, torch build, ruff, git hygiene, GPU lock, disk.
doctor:
	$(PYTHON) scripts/doctor.py

# Pre-registered GPU ablations, one at a time under the GPU lock (docs/ABLATIONS_V6.md).
gpu-ablations:
	bash scripts/queue_gpu_ablations.sh

# Render paper tables from results/bench.csv; builds experimental/paper/main.pdf only if latexmk is installed.
paper:
	$(PYTHON) scripts/make_paper_tables.py --out experimental/paper/tables
	@if command -v latexmk >/dev/null; then cd experimental/paper && latexmk -pdf -interaction=nonstopmode main.tex; \
	else echo "latexmk not found: tables rendered, PDF skipped"; fi

# Static project page (self-contained, placeholders where results are missing).
site:
	$(PYTHON) scripts/make_site.py --out site/index.html

# Regenerate dvc.yaml/params.yaml from synth/dag.py STAGE_GRAPH; dvc-check fails if they drifted.
dvc-yaml:
	$(PYTHON) scripts/make_dvc_yaml.py

dvc-check:
	$(PYTHON) scripts/make_dvc_yaml.py --check

# ---- One-command reproducibility (docs/PLAN.md section 9) ----------------------------------------
# Preview without running anything: `make -n reproduce-fuji` (same as `make --dry-run`).
# Heavy: needs the GPU env (GPU_PYTHON), the raw Fuji-SfM / FruitNeRF data, and hours of GPU time.
# Settings come from the frozen file (configs/fuji_core.yaml); nothing is tuned here. Runs append to
# results/bench.csv and the runner skips finished rows, so an interrupted run resumes.
GPU_PYTHON ?= .venv-gpu/bin/python
FUJI_DATA ?= data/fuji_sfm
FRUITNERF_DATA ?= data/fruitnerf
FUJI_BUDGET_MIN ?= 600
RUN = PYTHONPATH=. $(GPU_PYTHON)

# Copy results/benchmark_summary.csv into the web app (the deployed copy).
sync-results:
	cd web && npm run sync:results

fuji-data-check:
	@test -d $(FUJI_DATA) || { echo "missing $(FUJI_DATA): run scripts/download_fuji_sfm.sh <empty-dir>, unpack, link as $(FUJI_DATA)" >&2; exit 2; }

fruitnerf-data-check:
	@test -d $(FRUITNERF_DATA) || { echo "missing $(FRUITNERF_DATA): download the Zenodo 10869455 zips into it (see docs/GATES.md, R7)" >&2; exit 2; }

# Fuji-SfM raw data -> registration overview -> frozen-config test-split benchmark -> report -> web.
reproduce-fuji: fuji-data-check
	$(RUN) scripts/run_fuji_core.py overview
	$(RUN) scripts/run_fuji_core.py bench --split test --config configs/fuji_core.yaml --budget-min $(FUJI_BUDGET_MIN)
	$(PYTHON) -m bench.fuji_report
	$(MAKE) sync-results

# FruitNeRF zero-shot: the nine-tree results are the Pivot A sweep, so this target rebuilds them from the
# committed sweep CSVs (CPU, no raw data, no GPU). Per-image re-detection needs data/fruitnerf and the
# GPU env and is not part of this target (docs/DEVIATIONS.md, A16).
reproduce-fruitnerf: reproduce-pivot-a

# ---- CPU-only reproduction from committed files (A16) --------------------------------------------
# Each target rebuilds into a temp dir and compares byte for byte with the committed outputs.
# FIGURES=warn tolerates PNG byte differences from another matplotlib build (CI uses it).
FIGURES ?= strict
REPRO = $(PYTHON) scripts/reproduce_check.py --figures $(FIGURES)

reproduce-pivot-a:
	$(REPRO) pivot-a

reproduce-k20:
	$(REPRO) k20

reproduce-sparsecount:
	$(REPRO) sparsecount

reproduce-cpu: reproduce-pivot-a reproduce-k20 reproduce-sparsecount
