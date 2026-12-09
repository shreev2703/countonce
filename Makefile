# Thin targets over the rerunnable synthetic-data DAG (stamps decide what actually reruns).
PYTHON ?= $(shell command -v python3 || command -v python)
DAG_CONFIG ?= configs/dag.yaml
CLI = countonce dag

.PHONY: reproduce-fuji reproduce-fruitnerf sync-results fuji-data-check fruitnerf-data-check dvc-yaml dvc-check paper site dag dag-status dag-force recipe validate episodes train evaluate lint test

dag:
	$(CLI) run --config $(DAG_CONFIG)

dag-status:
	$(CLI) status --config $(DAG_CONFIG)

dag-force:
	$(CLI) run --config $(DAG_CONFIG) --force

recipe validate episodes train evaluate:
	$(CLI) run --config $(DAG_CONFIG) --from $@

lint:
	ruff check .

test:
	pytest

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

# FruitNeRF zero-shot: loader check, then the R7 runner (not written yet, so this stops with a
# clear error rather than faking a run), then the same report + web sync.
reproduce-fruitnerf: fruitnerf-data-check
	$(RUN) -m bench.datasets.fruitnerf
	@test -f scripts/run_fruitnerf.py || { echo "scripts/run_fruitnerf.py not written yet (R7 blocked, see docs/GATES.md)" >&2; exit 2; }
	$(RUN) scripts/run_fruitnerf.py --config configs/fuji_core.yaml
	$(PYTHON) -m bench.web_summary
	$(MAKE) sync-results
