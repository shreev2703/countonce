# Gates and roadblocks

Log decision-gate failures (PLAN §21) and genuine roadblocks (missing credentials, gated weights,
broken downloads, two failed fix attempts) here: exact error, what was tried, what is needed.

Every `##` heading ends in its status: **open** (with an owner) or **resolved**. Text under a resolved
heading is a historical record and may describe things as they stood then.


## 2026-11-24: Human actions needed (logged by tech-lead audit, not overnight tasks) — resolved (audit snapshot; open items carried to the open sections at the end)

- **Dev environment:** countonce has no venv. `ruff`/`pytest` currently run from the read-only
  the sibling VGGT benchmark repo venv, and mypy has never been run. Needed: create `countonce/.venv` (Python 3.11) and
  `pip install -e .[dev,recon]`, then run `mypy` once.
- **Gates G0 / G1 (PLAN §21):** need the niche interviews and professor meeting (PLAN §20) before they
  can be decided. `docs/RELATED_WORK.md` has `TODO: verify` items that need a full-paper read.
- **Gate G2 (PLAN §21):** needs one foliage capture and one easy capture, then a VGGT run on the GPU.
- **Own captures + hand counts (PLAN §9.2):** 10–20 scenes, plus identity labels on 3–5 of them.
- **Fuji-SfM download and license (PLAN §9.1):** ~6.9 GB from Zenodo 3712808. The license is conflicting (see
  `docs/DATASETS.md`). Read `LICENSE.txt` and confirm the file layout so the loader's format TODOs can be closed.
- **Detector weights:** CountGD and GroundingDINO checkpoints need to be downloaded on a networked session
  before the real detector adapters can be checked end to end.

## Detector weights needed (2026-11-24, detector interface task) — open (owner: Shreev; CountGD only, GroundingDINO HF resolved)
- CountGD: clone niki-amini-naieni/CountGD, download its checkpoint (`checkpoint_fsc147_best.pth`) and the GroundingDINO Swin-B base weights it builds on; then implement `CountGDDetector._load`/`_infer` (currently stubs) and verify the output-format `TODO` in `countonce/detect/countgd.py`.
- GroundingDINO (**resolved 2026-11-24 for the HF backend**: `grounding-dino-tiny` runs for real, see `docs/DEVIATIONS.md`; only the optional original-package path below is still unverified): `pip install groundingdino` (IDEA-Research), config `GroundingDINO_SwinT_OGC.py` and `groundingdino_swint_ogc.pth`; run `GroundingDinoDetector` once on a real frame to confirm `predict` score/box conventions.

## 2026-11-24: Second tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Still open from the first audit: the countonce venv plus a first mypy run, G0/G1 interviews and the professor meeting, the G2 captures, own captures and hand counts, the Fuji-SfM download and license check, and the detector weights.
- **Baselines 5-6 (C-DOG, CountVid) and 7 (DG-Net):** these need their repos and weights cloned and downloaded on a networked session, plus the RGBD-VideoCount/VideoCount data. They are not queued until that is done. Once it is, log failures to run in DEVIATIONS (PLAN §9.3).
- **Labeling tool for identity labels (PLAN Phase 2):** this is useful only once real captures exist. It will be queued after the first captures land.
- **CI:** the workflow file will be added locally. Pushing it and enabling Actions on GitHub is a human step.

## 2026-11-24: Third tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- All 22 earlier overnight tasks are checked. `pytest` passes (157 tests) and `ruff check .` is clean, both
  still run from the sibling VGGT benchmark repo venv. mypy is still not installed anywhere, so the countonce venv item above stays open.
- **Frontier VLM baseline (PLAN §9.3 item 8):** needs API keys (Anthropic, Google, OpenAI), a spending cap
  and your approval of the prompt and the scene subset before any paid call. The harness can be built with a fake
  client later, but no real run happens without you.
- **Kubric / BlenderProc rendering (PLAN §10.2, Phase 3):** needs Docker in WSL2 and a GPU-render test on the
  RTX 5070. This has to be done interactively. Until it is, the matcher trains on numpy geometry episodes only.
- **Golden GPU regression runner (PLAN §16B.2):** setting up the self-hosted runner (a separate low-privilege
  WSL distro and a GitHub registration token) is a human step.
- **Web product (PLAN §14, §17):** mockups need your approval before any frontend code. The API/DB work waits
  until the Core benchmark has real numbers.
- **Real-data numbers:** every queued task is tested only on synthetic or tmp fixtures. Results tables and figures stay
  `TODO: fill from results` until the Fuji-SfM download, the detector weights and your own captures exist.

## 2026-11-24: Fourth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 26 earlier overnight tasks are checked. `pytest` passes 229 tests and `ruff check .` is clean, both still run from
  the sibling VGGT benchmark repo venv. mypy is still not installed in any environment, so the countonce venv item stays open.
- **Track J dependencies (PLAN §16B.1):** `pyarrow`, `duckdb`, `webdataset` and `dvc` are not installed anywhere, so the
  Parquet feature store, DuckDB catalog, WebDataset shards and DVC versioning are not queued yet (their tests would only skip).
  Needed: add them to the countonce venv, `dvc init`, and choose a remote (local disk or R2 credentials).
- **v3 checkpoint:** no matcher has been trained. A real training run on the RTX 5070 (a 1,000+ episode synth set) is needed before
  `co_v3_vggt` produces benchmark rows. Run it interactively so the GPU, time budget and results can be watched.
- **VLM baseline:** the harness is queued with paid calls disabled by default. Real runs still need API keys, a spending cap, and
  your approval of the prompts and the scene subset (see the third audit).
- **Kubric/BlenderProc rendering:** still human-gated. The renderer-agnostic recipe and validation gates are queued. The renderers
  are not.

## 2026-11-24: Fifth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 35 earlier overnight tasks are checked. `pytest` passes 345 tests and `ruff check .` is clean, both still run from
  the sibling VGGT benchmark repo venv. mypy is still not installed anywhere (its `bin/mypy` is missing), so the pre-commit mypy hook
  has never run. The countonce venv item stays open.
- **Privacy region detector weights:** the installed `cv2` (5.1.0) has no bundled Haar cascades. For face/plate blurring to run for real,
  download a face model (e.g. OpenCV YuNet ONNX or `haarcascade_frontalface_default.xml`) and a plate cascade, and set their paths
  in config. The queued task builds the blur/mask plumbing with a fake detector only.
- **Unimplemented backbones/detector in `run()`:** `countgdpp`, `vggt_omega` and `vggt_t3` still raise `NotImplementedError` in
  `countonce/pipeline.py`. They need gated or unreleased weights (CountGD++, VGGT-Ω non-commercial gated weights, VGG-T³ code/weights), so
  they are not queued.
- **Track F GPU measurements:** the queued optimization switches and `docs/PROFILE.md` generator are CPU-tested only. Filling the
  profile table needs an interactive RTX 5070 run with VGGT and detector weights present.
- **Web API/DB/queue (PLAN §14.2-14.4):** still deferred until the Core benchmark has real numbers, and the frontend still waits for mockup approval.

## 2026-11-24: Sixth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 47 earlier overnight tasks are checked. `pytest` passes 402 tests (1 skipped) and `ruff check .` is clean, both
  still run from the sibling VGGT benchmark repo venv. mypy is still not installed, so the countonce venv item stays open.
- **Web product deps (PLAN §14.2-14.4, §14.8 idempotency/resumable uploads):** `fastapi`, `httpx`, `sqlalchemy` and a Postgres instance
  are not available, and the frontend still waits for mockup approval. The API, idempotency keys and load test stay unqueued until you
  approve mockups and add those deps. The correction tools are queued as a backend only.
- **MCP server:** the `mcp` package is not installed. The queued task builds the tool function and a lazily imported server. To run it
  for real, install the `mcp` extra and register the server in a Claude client yourself.
- **Golden gate runner:** the queued task adds the workflow and comparison script only. Registering the laptop as a self-hosted runner
  (a separate low-privilege user in its own WSL2 distro, restricted to this repo) is yours to do, and so is choosing the 5 real golden
  scenes after captures exist.
- **Track J (Parquet/DuckDB/WebDataset/DVC):** `pyarrow` and `duckdb` are still missing, so it stays unqueued (see the fourth audit).

## 2026-11-24: Seventh tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 54 earlier overnight tasks are checked. `pytest` passes 477 tests (2 skipped) and `ruff check .` is clean in
  the sibling VGGT benchmark repo venv. A countonce `.venv` now exists (uv, **Python 3.12.3**, dev extra only). In it, 5 test modules fail to collect
  (matplotlib/torch missing) and `mypy countonce` reports 65 errors. Both are queued as fixes. Human items: decide whether the venv should be
  3.11 to match CI (`setup-python 3.11`), then `uv pip install -e .[dev,recon,mcp]` (torch for `sm_120` needs the CUDA 12.8+ wheel index).
- **SAM/SAM2 weights** (RESOLVED 2026-11-24 through Hugging Face: `facebook/sam2.1-hiera-small`, public, ungated, Apache-2.0, used by `Sam2HfMaskProducer`; only the `sam2`-package path still needs a manual checkpoint): download a checkpoint (e.g. `sam2_hiera_small.pt`) on a networked session and set its path
  in config. The queued task builds and tests only the box-fill/fake producer.
- **Human baseline study (PLAN §9.3 item 10):** the queued task builds the count sheets and the scoring harness only. Recruiting 3–5
  participants, running the timed sessions, and collecting the CSV need you, and they need real captures with hand counts first.
- **Model registry promotion on real data:** the promotion gate will be tested on synthetic/fake checkpoints. A real promotion needs a trained v3
  checkpoint (see the fourth audit) and the frozen real test split.
- **Still unqueued (dependencies or approvals missing):** the web API/DB/queue/worker and load test (fastapi/sqlalchemy/Postgres plus mockup
  approval); Track J Parquet/DuckDB/WebDataset/DVC (pyarrow/duckdb); OpenTelemetry (needs the API and an exporter account); Triton kernel and
  FP8/NVFP4 (interactive GPU); VGGT-Ω/VGG-T³/CountGD++ backends (gated weights); OneScene-Bench, RGBD-VideoCount and VideoCount loaders plus the
  C-DOG/CountVid/DG-Net baselines (downloads); HF Space/model/dataset releases (needs results and your accounts).

## 2026-11-24: SAM weights for the mask producer — resolved (Hugging Face SAM 2.1, see below)
- `Config.masks: sam` needs the `sam2` package and a SAM 2 checkpoint, e.g. `sam2_hiera_small.pt` (config `sam2_hiera_s.yaml`), downloaded
  by you on a networked session and set as `mask_checkpoint`. Nothing was downloaded; `sam` mode raises `MaskModelUnavailable` when missing.
  The queued task built and tested only the `box_fill` producer and a fake. The bench ablation row uses `box_fill` for that reason.

## 2026-11-24: Eighth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 61 earlier overnight tasks are checked. In the countonce `.venv` (Python 3.12, dev extra only), `pytest` gives 480 passed and
  22 skipped, `ruff check .` is clean and `mypy countonce` reports no issues (70 files). The 22 skips are missing torch, matplotlib, cv2, mcp and
  pycolmap. The 69 skipped-module tests pass in the sibling VGGT benchmark repo venv. CI has the same blind spot, so a `full-cpu` CI job is queued.
- **License choice (PLAN §16, §24):** the repo has no LICENSE. Pick the code license yourself (e.g. MIT or Apache-2.0 for the code).
  Several dependencies and weights are non-commercial (VGGT, VGGT-Ω, possibly Fuji-SfM; see `docs/DATASETS.md`, `docs/MODEL_SURVEY.md`),
  so the README needs a note on that whatever you choose. The queued hygiene task deliberately skips the LICENSE file.
- **Local job queue vs. "API/DB deferred":** the queued queue/worker task uses stdlib sqlite only and has no web API, Postgres or frontend, so it
  needs neither new deps nor mockup approval. FastAPI, Postgres, auth, SSE and the frontend stay unqueued until mockups are approved and
  `fastapi`/`sqlalchemy`/a Postgres instance are added.
- **Identity labelling itself:** the queued labeling tool only builds the tool. Labelling 3–5 real scenes needs your captures first.
- **Still unqueued (unchanged from the seventh audit):** Track J Parquet/DuckDB/WebDataset/DVC and the OLTP→OLAP export (pyarrow/duckdb missing);
  OpenTelemetry; Triton kernel and FP8/NVFP4 (interactive GPU); VGGT-Ω/VGG-T³/CountGD++ backends (gated weights); the real CountGD/GroundingDINO
  forward passes (weights); dataset loaders and the C-DOG/CountVid/DG-Net baselines (downloads); HF releases; cloud GPU worker (account and billing).
- **Remaining autonomous work after this batch is thin:** almost every remaining PLAN item needs data, weights, GPU time, new deps or your approval.
  The best next unblockers are installing `pyarrow`+`duckdb` (unlocks Track J), approving mockups and adding `fastapi`/`sqlalchemy` (unlocks the
  web API), and downloading Fuji-SfM plus the detector weights (unlocks real Core numbers).

## 2026-11-24: Ninth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 69 earlier overnight tasks are checked. In the countonce `.venv` (now with CPU torch), `pytest` gives 573 passed and 3 skipped
  (mcp, pycolmap x2), and `ruff check .` is clean. **`mypy countonce` regressed to 3 errors** (privacy.py, appearance.py, vggt.py). The fix is queued first.
- **Uncommitted `docs/archive/PLAN.md` edit:** the working tree has a formatter-only diff in the §7 code blocks (comment spacing, blank lines). The audit
  did not commit it. Keep it or `git checkout docs/archive/PLAN.md`, your choice.
- **Cost rates:** the queued cost-per-job task leaves `cost_per_hour` null. Set the laptop electricity rate and a cloud GPU price yourself.
- **Pre-flight browser port and web API:** the queued pre-flight task is the Python reference only. The browser version, FastAPI endpoints, SSE,
  Google sign-in and Postgres still wait for mockup approval plus `fastapi`/`sqlalchemy`/Postgres (unchanged from the eighth audit).
- **OpenTelemetry export:** the queued tracing task writes local JSONL traces. Sending them to Grafana Cloud/Honeycomb needs an account and
  an OTLP endpoint/token from you.
- **Still unqueued (unchanged):** Track J (pyarrow/duckdb), Triton kernel and FP8/NVFP4 (interactive GPU), VGGT-Ω/VGG-T³/CountGD++ (gated weights),
  real CountGD/GroundingDINO/SAM forward passes (weights), the Fuji-SfM download and license, the C-DOG/CountVid/DG-Net baselines and video datasets,
  Kubric rendering (Docker), a v3 training run on the GPU, the cloud worker and cold-start measurements (account and billing), HF releases, the LICENSE choice,
  captures, interviews and the professor meeting.
- **Autonomous work after this batch is nearly exhausted.** After these 6 tasks, the remaining PLAN items all need data, weights, GPU time,
  new dependencies or your approval. Biggest unblockers: Fuji-SfM plus the detector weights (real Core numbers), `pyarrow`+`duckdb` (Track J), and mockup approval (web product).

## 2026-11-24: Tenth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 75 earlier overnight tasks are checked. In the countonce `.venv`, the full `pytest` run gives 609 passed and 3 skipped, `ruff check .`
  is clean and `mypy countonce` reports no issues (79 files). **`tests/test_job_retention.py::test_cli` is flaky**: it failed once under `-x`, then passed
  on reruns, because share tokens can start with `-` and break argparse. The fix is queued first. The system PATH has no `ruff` or `rtk pytest`. Use `.venv/bin/…`.
- **Uncommitted working-tree diffs:** `synth/dag.py` and `examples/tiny_scene/generate.py` hold `ruff format` fixes, and the queued first task commits them.
  The formatter-only `docs/archive/PLAN.md` diff is still yours to keep or revert (unchanged from the ninth audit). Untracked `logs/`, `scripts/*.sh` and `uv.lock`
  are the orchestrator's own files and were left alone. Decide whether `uv.lock` should be committed.
- **Pilot and interviews:** the queued pilot-report task builds the generator and an empty `docs/INTERVIEWS.md` template. Running the pilot, recruiting
  3–10 users and doing the interviews are yours.
- **Load-test numbers:** the queued harness measures the sqlite queue on your laptop only. A real API load test (k6/Locust) waits for the FastAPI layer.
- **Still unqueued (unchanged):** Track J (install `pyarrow`+`duckdb`, both still missing from `.venv`), the web API/frontend/auth/SSE/Postgres and R2 multipart (mockup approval
  plus `fastapi`/`sqlalchemy`/Postgres), Triton kernel and FP8/NVFP4 (interactive GPU), VGGT-Ω/VGG-T³/CountGD++ and the real CountGD/GroundingDINO/SAM forward
  passes (weights), the Fuji-SfM download and license, the C-DOG/CountVid/DG-Net baselines plus RGBD-VideoCount/VideoCount, Kubric (Docker), the v3 GPU training run and
  sim-to-real ablations (data and GPU), the cloud worker and cold start (account), the OTLP endpoint, HF releases, the LICENSE choice, the demo video and project page, captures,
  interviews and the professor meeting.
- **After this batch, the autonomous backlog really is empty.** Every remaining PLAN item then needs data, weights, GPU time, new dependencies,
  accounts or your approval. Biggest unblockers, in order: Fuji-SfM plus the detector weights (real Core numbers), mockup approval plus `fastapi`/`sqlalchemy`
  (web product), and `pyarrow`+`duckdb` (Track J).

## 2026-11-24: Eleventh tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 82 earlier overnight tasks are checked. In the countonce `.venv`, `pytest` gives 653 passed and 3 skipped (mcp, pycolmap x2),
  `ruff check .` and `ruff format --check .` are clean, and `mypy countonce` reports no issues (84 files). The audit found no new bugs or stubs beyond the weight-gated
  `NotImplementedError` paths already logged (`countgdpp`, `vggt_omega`, `vggt_t3`, the CountGD forward pass).
- **Policy change on new PyPI deps:** earlier audits treated `pyarrow`/`duckdb` and `fastapi`/`httpx` as human-gated. They are public, non-credentialed
  installs, so this batch queues Track J, the OLAP export and the HTTP API, and each task installs its own extra into `.venv`. If an install fails (no network),
  the task logs it here and exits. The **frontend** still waits for your mockup approval. Postgres, R2, Google sign-in and deploys still need your accounts.
- **Still yours (unchanged):** the formatter-only `docs/archive/PLAN.md` diff (keep or revert), whether to commit `uv.lock`, the LICENSE choice, Docker in WSL2 (to build the
  queued worker image and run Kubric), HF account and uploads for the queued release scaffolding, GPU runs (v3 training, profiling, cold start, Triton, FP8/NVFP4),
  gated or large weights and datasets (Fuji-SfM, CountGD/GroundingDINO/SAM, VGGT-Ω/VGG-T³/CountGD++, video datasets, C-DOG/CountVid/DG-Net), the OTLP endpoint,
  cost rates, captures, hand counts, identity labels, interviews, the professor meeting, the pilot, the human baseline study, the demo video and the paper venue.
- **After this batch the autonomous backlog is empty.** Everything left in PLAN.md needs data, weights, GPU or Docker time, accounts or your approval.

## 2026-11-24: Twelfth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 89 earlier overnight tasks are checked. In the countonce `.venv`, `pytest` gives 708 passed and 4 skipped (safetensors, mcp, pycolmap x2),
  and `mypy countonce` reports no issues (91 files). **`ruff check .` fails (9 errors) and `ruff format --check .` flags 1 file, all in the untracked
  orchestrator script `scripts/hud.py`.** That breaks every task's lint gate, so the fix (ruff `extend-exclude`, not edits to your file) is queued first.
  The system PATH still has no `ruff` or `pytest`, so use `.venv/bin/…`.
- **Still yours (unchanged):** the formatter-only `docs/archive/PLAN.md` diff (keep or `git checkout docs/archive/PLAN.md`), whether to commit `uv.lock`, and whether to
  commit your orchestrator scripts (`scripts/hud.py`, `dashboard.sh`, `morning_review.sh`, `overnight_orchestrator.sh`). The queued task only excludes them from ruff.
- **New queued tasks that end at a human gate:** the Postgres store needs a real database URL (`COUNTONCE_PG_URL`, local Docker or Neon/Supabase) before its
  contract tests run for real. The S3/R2 storage backend needs R2 credentials and a bucket. The DVC scaffold needs you to choose and configure a remote.
  The FSC-147, WGISD, MinneApple and AppleGrowthVision download scripts are written but not run, so download them and check their licenses yourself.
  The detector fine-tuning harness needs CountGD weights plus those datasets and GPU time.
- **Still unqueued (unchanged):** frontend, 3D viewer and Google sign-in (mockup approval), deploys (Vercel/Render/Neon accounts), Gaussian-splat view toggle
  (gsplat GPU pipeline and mockup), Triton kernel and FP8/NVFP4 (interactive GPU), VGGT-Ω/VGG-T³/CountGD++ and real detector/SAM forward passes (weights), Kubric and
  the worker image build (Docker), the v3 GPU training run, the cloud worker, the OTLP endpoint, HF uploads, the LICENSE choice, captures, hand counts, identity labels,
  interviews, the professor meeting, the pilot, the human baseline study, the frontier-VLM baseline run (API keys and spend), the demo video and the paper venue.
- **After this batch the autonomous backlog is truly exhausted.** The next audit should only queue bugs or regressions.

## Object storage against real R2 — open (owner: Shreev)
- `S3BlobStore` and the cache/upload/worker routing pass the contract suite on `moto` only. To verify on Cloudflare R2: create a bucket and an API token, set `COUNTONCE_STORAGE=s3`, `COUNTONCE_S3_BUCKET`, `COUNTONCE_S3_ENDPOINT_URL=https://<account-id>.r2.cloudflarestorage.com`, `COUNTONCE_S3_ACCESS_KEY_ID`, `COUNTONCE_S3_SECRET_ACCESS_KEY` (`COUNTONCE_S3_REGION=auto`), install `.[storage]`, then run a worker with `--storage s3` and fetch a presigned URL by hand. Also set a bucket CORS rule before browser uploads use `presign_put`.

## DVC remote (R2) — open (owner: Shreev)
`dvc.yaml`/`params.yaml` are committed but no DVC remote is configured. Needs a human: create the
R2 bucket, then `dvc remote add -d r2 s3://<bucket>/dvc`, set the endpoint URL and credentials
(local, not committed), `dvc push`. Until then `dvc.lock`/data stay local.

## Real CountGD fine-tune (Track D) — open (owner: Shreev)
- **Gate:** CountGD weights (and the real MinneApple/WGISD/Fuji-SfM downloads). The harness (`countonce finetune-detector`, `scripts/make_detector_adaptation_report.py`) is tested with a tiny fake torch detector only. Needs a human to fetch the weights and supply a module factory; layer names in `configs/finetune.yaml` are `TODO: verify`.

## 2026-11-24: Thirteenth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: all 96 earlier overnight tasks are checked. In the countonce `.venv`, `pytest` gives 870 passed and 22 skipped (19 Postgres contract cases with no
  `COUNTONCE_PG_URL`, plus mcp and pycolmap x2). `ruff check .`, `ruff format --check .` and `mypy` (109 files) are clean, and `git status` is clean.
- **Bugs found and queued:** (1) the CI `full-cpu` job should fail, because `dvc` isn't installed there, so the DVC test skips outside the
  `check_skips.py` allow-list. (2) `synth/shards.pack_shards` leaks an open tar handle and a partial shard on error, and 18 tests leak file handles.
  (3) `bench/vlm/parse` reads "Confidence: 80%" as a count of 80 and "No apples are visible." as a parse failure instead of 0.
- **The GPU is not human-gated:** this machine has an RTX 5070 Laptop GPU (8 GB) and the public `facebook/VGGT-1B` weights cached under `~/.cache/huggingface`.
  So this batch queues the first real-VGGT run and baseline profile (color-blob detector, tiny scene, capped at 20 minutes, its own `.venv-gpu`, leaving
  the VGGT benchmark repo untouched). Earlier audits listed "GPU runs" as yours. If you'd rather watch GPU runs yourself, delete that task before the orchestrator reaches it.
- **Mockups:** the queued task only *produces* static mockups in `docs/mockups/`. **Your approval** is still required before any `frontend/` code, and the
  frontend, 3D viewer and Google sign-in stay unqueued until you approve.
- **Still yours (unchanged):** a real Postgres (Neon/Supabase) and R2 bucket and credentials, the DVC remote, deploys (Vercel/Render), the OTLP endpoint, HF uploads,
  the LICENSE choice, Docker in WSL2 (Kubric, the worker image build), gated or large weights and datasets (CountGD/GroundingDINO/SAM, VGGT-Ω/VGG-T³/CountGD++,
  Fuji-SfM, the video datasets, the crop datasets and their license checks), the v3 GPU training run at full scale, Triton and FP8/NVFP4 experiments, frontier-VLM
  API spend, captures, hand counts, identity labels, interviews, the professor meeting, the pilot, the human baseline study, the demo video and the paper venue.
  Also still yours from earlier audits: whether to commit `uv.lock` and the orchestrator scripts.
- **After this batch:** the remaining PLAN.md work needs your approval (frontend), accounts (deploys, Postgres/R2 hosting), gated weights or data, or Docker.

## Mockup approval (PLAN §17) — resolved (superseded by PLAN §0.1 rule 5: review after the build, H2)

Static mockups are in `docs/mockups/` (upload, progress, results, history, states) with an approval checklist in `docs/mockups/README.md`.
**Shreev must approve (or request changes) before any `frontend/` code starts.** No screenshots yet: `playwright` is not installed,
so `scripts/render_mockups.py` skips; open the HTML files directly or install playwright and rerun.

## 2026-11-24: Fourteenth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state: at HEAD the code is healthy (`ruff check .`, `ruff format --check .` and `mypy countonce` (112 files) are clean), but **task 102 (API load test) was
  marked `[x]` without being committed**. Its untracked and modified files are still in the working tree, and with them `pytest` gives 938 passed, 26 skipped and
  **2 failed** (`test_coldstart.py::test_report_with_and_without_rows` and `test_loadtest_api.py::test_rate_limit_produces_429_and_still_reconciles`). Finishing
  and committing it is queued first. The audit left those files untouched. `runs/` (generated outputs) is untracked and not gitignored, and the same task fixes that.
- **Fuji-SfM is resolved:** it is downloaded and unpacked in `data/fuji_sfm/`, and `LICENSE.txt` says **CC BY-NC-SA 4.0** (research and education only). No images or derived GT
  may go into git, an HF dataset or a commercial product. The loader verification and the first real Core benchmark are queued.
- **Detector and mask weights partly resolved:** `IDEA-Research/grounding-dino-tiny` and `facebook/sam2.1-hiera-small` are public, ungated and Apache-2.0 on the HF Hub, and they
  load through `transformers`. The real forward passes are queued. **CountGD is still yours:** its checkpoint and the GroundingDINO Swin-B base aren't on an ungated HF repo
  this audit could confirm, so `CountGDDetector` stays a stub.
- **GPU tasks queued:** the Fuji-SfM benchmark (90 min cap) and a capped v3 training run (45 min cap). If you'd rather watch GPU runs, delete those tasks before the orchestrator reaches them.
- **Still yours (unchanged):** **mockup approval** (`docs/mockups/`) before any `frontend/` code, plus the frontend, 3D viewer and Google sign-in after it; own captures, hand counts and
  identity labels (the own-capture half of Core); a real Postgres and R2 bucket with credentials, the DVC remote, deploys, the OTLP endpoint, HF uploads, the LICENSE choice (note that
  Fuji-SfM is NC-SA); Docker (Kubric, the worker image); CountGD/CountGD++/VGGT-Ω/VGG-T³ weights; the video datasets and C-DOG/CountVid/DG-Net baselines (CountVid is a Core baseline,
  so it is the biggest remaining Core gap); frontier-VLM API spend; interviews, the professor meeting, the pilot, the human baseline study, the demo video and the paper venue; and
  whether to commit `uv.lock` and the orchestrator scripts.

## 2026-11-24: SAM weights resolved through Hugging Face — resolved
- `Config.masks: sam` without `mask_checkpoint` now uses `Sam2HfMaskProducer` (`facebook/sam2.1-hiera-small`, public, ungated, Apache-2.0), downloaded from the HF Hub on first use. No manual download is needed; the earlier "SAM weights" human action above is closed. Setting `mask_checkpoint` still selects the `sam2`-package adapter.

## 2026-11-24: Fifteenth tech-lead audit (the two `[!]` tasks were not real gates) — resolved (non-gates; re-queued work done)
- Audit state at `af6dba0`: `pytest` 957 passed and 29 skipped, and `ruff check .`, `ruff format --check .` and `mypy countonce` (112 files) are all clean.
- **"First real Core benchmark on Fuji-SfM" (`[!]`):** the session hit the orchestrator's 40-turn cap (`error_max_turns`, log `logs/overnight_20261124_1502/181914_*.log`), so this was not a credential or weights gate. It had written `bench/fuji_core.py` and `scripts/run_fuji_core.py` (WIP commit `7e23718`, untested) and got one east-side overview run through (peak VRAM 5.5 GB, no OOM). It was then stuck registering VGGT windows to the GT frame. Its last diagnostic, which loaded the 542k-point GT cloud, was killed with **exit 137** (host RAM, 15 GB total). `.venv-gpu` has no `pandas`. The task is re-queued as a cleanup/tests task plus three bounded steps (train-split thresholds, resumable test-split runs, CPU-only report).
- **"First capped v3 matcher training run" (`[!]`):** also stopped at the 40-turn cap (log `184420_*.log`). The training is **Python-bound: 703 s for epoch 1** of 800 episodes at about 11% GPU utilisation (epoch-1 val_f1 0.368; this is a partial run, not a result). It is re-queued as a training speed-up task, then a fresh capped run.
- **Orchestrator note (human):** GPU tasks that wait on long runs with background monitors burn turns. Either raise the per-task turn cap for GPU tasks or keep them split as above. The new tasks tell agents to run GPU jobs in the foreground under `timeout`.
- **Still yours (unchanged from the fourteenth audit):** mockup approval before any `frontend/` code; own captures, hand counts and identity labels; CountGD/CountGD++/VGGT-Ω/VGG-T³ weights; CountVid/DG-Net/C-DOG and the video datasets; real Postgres/R2/DVC remote/OTLP/deploys; HF uploads; frontier-VLM spend; the LICENSE choice (Fuji-SfM is CC BY-NC-SA, VGGT-1B is non-commercial); interviews, the professor meeting, the pilot, the human baseline study and the demo video.

## 2026-11-24: Fuji Core step 2 and report re-run blocked — resolved (superseded by M8)
- Step 2 (test-split runs) and the report re-run were blocked because step 1 had not frozen `configs/fuji_core.yaml`,
  so `results/bench.csv` had no Fuji rows. No test-split run was started without frozen thresholds and no cell was filled.
- The report re-run was retried 23 times while blocked. The third to twenty-third retries are the commit range
  `3737ddc`..`2afa977` (history left as is).
- M8 superseded all of these: it froze the config, ran the test trees into `results/bench.csv` and filled the report.

## 2026-11-25: Sixteenth tech-lead audit — resolved (audit snapshot; open items carried to the open sections at the end)
- Audit state at `c3e5655`: all 119 earlier tasks are checked. `ruff check .`, `ruff format --check .` and `mypy countonce` (112 files) are clean. `pytest -m "not slow and not gpu"` gives 988 passed and 26 skipped (21 Postgres with no `COUNTONCE_PG_URL`, plus mcp and pycolmap x2 in `.venv`).
- **Bug found and queued:** the Fuji-SfM test-split numbers now in the README and `docs/RESULTS_FUJI.md` come from an evaluation protocol with visible defects. About half of the k=3/5 windows have GT = 0, miss rate is about 0.95 where it is defined, assoc F1 is set on only 54 of 320 rows, Tree06/west k=5 returns 0 for every method, and no row records `low`/`high`. **Until the queued protocol fix and re-run land, treat those numbers as provisional and do not quote them.** The queued order is: protocol fix (CPU), re-run, the sync and COLMAP baselines, the sweep axes, v3 on Fuji (G4 evidence), conformal and slicing on real rows, then docs.
- **Orchestrator note (human):** the "Fuji Core report re-run" task was retried 23 times while its dependency was unmet. Each retry made a no-op commit (`3737ddc`..`2afa977`) and added GATES/DEVIATIONS entries. Consider having the orchestrator skip a task after 2 consecutive gate logs, or mark it `[!]` so it is not retried. The last queued task cleans up the entries; rewriting history is your call (never done automatically).
- **Gate G4 (v3 vs. v2 on real data):** the v3-on-Fuji task only produces the evidence. **The decision is yours.** The same applies to G3 once the re-run report exists.
- **Still yours (unchanged from the fifteenth audit):** mockup approval (`docs/mockups/`) before any `frontend/` code, plus the frontend, 3D viewer and Google sign-in after it; own captures, hand counts and identity labels (Phase 1-2 own-scene half of Core, and the 5-real-scene "Done when" of Phase 1); CountGD/CountGD++/VGGT-Ω/VGG-T³ weights; CountVid/DG-Net/C-DOG and the video datasets (CountVid is still the largest Core baseline gap); a real Postgres (the 21 skipped contract tests need `COUNTONCE_PG_URL`), R2, DVC remote, OTLP endpoint and deploys; HF uploads; frontier-VLM API spend; Docker (Kubric, the worker image); the LICENSE choice (Fuji-SfM is CC BY-NC-SA, VGGT-1B is non-commercial); interviews, the professor meeting, the pilot, the human baseline study, the demo video and the paper venue.
- **After this batch:** the remaining autonomous PLAN.md work is the Fuji fine-tune ablation with at least 3 seeds (Phase 3), which waits on G4. Everything else needs the human items above.

## 2026-11-25: Gate G3 (geometry helps) on Fuji-SfM, M8 evidence — open (owner: Shreev, decision)
- **Recommendation: G3 not met (mixed).** On the 8 frozen test trees (320 rows, protocol `fuji_core_v2`), v1/v2 beat Sum in most slices at k=10 and 20 but not at k=3/5, and beat Max in most slices only at k=20 (v2 vs Max paired MAE diff -51.9, CI [-81.7, -20.3]); Max has the lowest MAE at k=10 (31.1 vs v2 40.1). Table and per-slice counts: `docs/RESULTS_FUJI_ANALYSIS.md`.
- Failure sources (k=10, no oracle geometry available on Fuji): the detector (about 121 false positives and 52 misses per window) is the largest error, then duplicates from association (34-37 per window even with perfect detections).
- Fallback per PLAN §21: publish the honest mixed result; the final decision and any redirect (detector first, then association) is the owner's. Does not decide G4.

## 2026-11-25: OneScene-Bench images not published (found during M10; does not block M10) — open (owner: Shreev)
- `github.com/swathisuhas/OneScene-Bench` holds parquet annotations whose image fields are relative paths with no bytes (checked first rows of three files), and the repo tree has no image files.
- Needed before the Strong-tier OneScene evaluation: get the images from the authors, or rebuild them from DL3DV-10K under its terms (yours: it needs accepting terms or contacting the authors). `bench/datasets/onescene.py` also needs rewriting for the parquet layout.

## 2026-11-25: Google OAuth client needed (does not block M16) — open (owner: Shreev)
- The sign-in code is in place but has never run against Google. Yours: create an OAuth web client, add `<origin>/api/auth/google/callback` as a redirect URI, set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `COUNTONCE_AUTH_SECRET`, `COUNTONCE_SESSION_SECRET` and `COUNTONCE_PUBLIC_URL`, and leave `COUNTONCE_DEV_AUTH` unset in public.

## M18: hosted deployment — open (owner: Shreev)
Create the two Vercel projects, Neon Postgres and the R2 bucket, then follow `docs/DEPLOY.md`. Until then "frontend talks to the deployed API" is verified only locally.

## M19: GPU end-to-end — open (owner: Shreev)
Run once on the laptop: start the API and `web/` dev server (see `web/README.md`), run `scripts/start_worker.sh`, upload photos at `/new` and confirm the result page. Not run overnight (needs a GPU session and a browser).

## M20: live demo URL — open (owner: Shreev)
No hosted frontend exists (see M18 above). After deploying, replace the "Live demo: not hosted yet" line in `README.md` with the URL.

## M20: five-view VGGT run failed through the CLI on WSL2 8 GB — resolved
The CLI's `expandable_segments:True` gave `CUDA driver error: device not ready`. `configure_allocator()`
now leaves the allocator alone on WSL (`countonce/oom.py`); 3 of 3 five-view runs succeed without an override.

## M21: one step left for a human (2026-11-25) — open (owner: Shreev)
`CLAUDE.md` is still tracked and still contains personal paths, so M21 is not done. The user-level
`guard_commit.py` PreToolUse hook rejects any agent commit whose staged paths include `CLAUDE.md`,
including its removal from the index. The hook was not bypassed. Everything else in M21 is committed.

To finish, from your own shell in the repo: `git rm --cached CLAUDE.md`, then
`git commit -m "chore(repo): untrack agent rules file (M21)"`, then tick M21 in the local task file.
The file stays on disk and is already in `.gitignore`. Then remove the `xfail` marker and the
`CLAUDE.md` exemption in `tests/test_repo_hygiene.py`.

Before merging into `main` (which still tracks the agent files): back up the local copies. Checking out
`main` and then merging this branch deletes them from the working tree. Git history also still holds
them and their personal paths; history was not rewritten.

## M22: §0.6 rows left unticked (2026-11-25) — open (owner: Shreev)
The consistency pass is committed, but its "done when" is not met: only the reliable-path, tiny-scene and
README rows could honestly be ticked. M22 is left unchecked. What each other no-photo row needs:
- **Gate G3 (yours):** confirm or reject the "not met" recommendation above.
- **Repo hygiene (yours):** the M21 `CLAUDE.md` step, then push and check hosted CI.
- **Lighthouse (code):** resolved 2026-11-25. `/demo/tiny` performance went from a median 0.54 to 0.93
  (3 local runs); see DEVIATIONS.
- **Failure sources:** separating geometry from association needs data with oracle geometry.
- **Related work:** run experiments E1-E5 and read the remaining works (`docs/RELATED_WORK.md`).

Also found (fixed later via the `worker` extra): `docker/worker.Dockerfile` installs `.[recon,data]` without `transformers` or the
`vggt` package, so that image cannot run the default pipeline (the image has never been built). The
README setup was verified with `uv pip`, not plain `pip`, and resolved torch 2.15.0+cu132.

## 2026-11-25: Seventeenth tech-lead audit — open (owner: Shreev)
- Audit state at `f6392e3`: `ruff check .` clean; `pytest -m "not slow and not gpu"` gives 1113 passed, 27 skipped
  (Postgres without `COUNTONCE_PG_URL`, `mcp`, `pycolmap`), 1 xfail (the M21 `CLAUDE.md` hygiene test).
- **M5 was not a real gate:** its run stopped at the orchestrator's 40-turn cap (`error_max_turns`), leaving
  WIP in `bd60d83`. It is re-queued as M5a (harness) and M5b (tuning + v3 re-run), sized to fit one session.
- **Queued (autonomous, in order):** M5a, M5b, worker Docker image deps, order-invariance on Fuji (real data),
  sync and v3 on Fuji held-out trees (G4 evidence only), `/demo/tiny` Lighthouse performance, GATES cleanup,
  §28.5 quarantine of unproven Moon-tier modules into `experimental/`.
- **`TASKS_OVERNIGHT.md` is gitignored (M21, §0.1 rule 6).** This audit updated it locally and did not
  force-add it; only this file is committed.
- **Still yours (human only):**
  - Gate G3: confirm or reject the "not met (mixed)" recommendation above. Gate G4 when the Fuji v3 rows exist.
  - M21: `git rm --cached CLAUDE.md` and commit from your own shell, then drop the xfail in
    `tests/test_repo_hygiene.py`; push and check hosted CI.
  - H1 capture day (20-30 scenes, ≥3 zero-target), then P1-P5 run as agent tasks.
  - H5 accounts (Vercel x2, Google OAuth client, Neon, R2) and the M18 deploy; M19 GPU end-to-end from a browser;
    put the live URL in the README.
  - H2 frontend review, H3 interviews, H4 professor meeting, H6 ownership study, the demo video.
  - Docker (worker image build, Kubric), gated weights (CountGD/CountGD++, VGGT-Ω, VGG-T³), CountVid/DG-Net and
    the video datasets (E1-E3), OneScene-Bench images (E5), frontier-VLM API spend.
- **After this batch:** remaining PLAN work needs the photos (P1-P6) or the human items above. Oracle-geometry
  failure-source runs need a dataset with cameras (own captures with COLMAP, or rendered data in P6).

## 2026-11-25: Eighteenth tech-lead audit — open (owner: Shreev)
- Audit state at `426f112`: `ruff check .` clean; `pytest -m "not slow and not gpu"` gives 1091 passed, 26 skipped
  (Postgres without `COUNTONCE_PG_URL`, `pycolmap`), 1 xfail (the M21 `CLAUDE.md` test); `pytest experimental`
  gives 36 passed, 1 skipped (`mcp`).
- **Neither `[!]` task is a real gate.** M5b and "sync and v3 on Fuji held-out trees" both stopped at the
  orchestrator's 25-minute session timeout (exit 124). The Fuji test-split sync/v3 run kept going detached
  (PID 1692818, 56 of 128 rows per method at 20:45). Both are re-queued: the Fuji one as a task that finishes
  that run and never starts a second copy, and M5b as M5b-1 (resumable, parallel tuning launched detached) plus
  M5b-2 (test run and report).
- **Bug found:** a synthetic-component test wrote toy rows into `results/synth_component_tuning.csv` on every
  `pytest` run. The audit deleted the toy file; the fix and a guard against tests writing into `results/` and
  `docs/` are queued first.
- **Gap found:** `Config.assoc` defaults to `v1`, but PLAN §0.1 rule 1 names v2 (or sync if it wins on
  validation) and the README quickstart passes `--assoc v2`. Queued as a decision task that applies the rule to
  the Fuji validation numbers.
- **Also queued:** order-invariance at a gate where v2 and sync actually merge (the existing Fuji result is
  vacuous for them), and a 3.11 + 3.12 CI matrix (closes the environment item below).
- **Checked and not queued:** oracle-geometry failure-source runs on Fuji. Fuji-SfM has no dataset cameras or
  depth (`scripts/run_failure_sources_fuji.py`), so they need own captures with COLMAP or rendered data (P2/P6).
  No Strong-tier scaffolding is queued: PLAN §4 rules 9-11 and §0.1 rule 2 forbid it until the Core rows are
  done, and those rows need the photos.
- **`TASKS_OVERNIGHT.md` stays gitignored** (M21, §0.1 rule 6). The audit updated it locally and did not
  force-add it; only this file is committed.
- **Still yours (human only), unchanged from the seventeenth audit:** G3 decision (and G4 once the Fuji v3
  rows are complete); the M21 `CLAUDE.md` untrack and a push to check hosted CI; H1 capture day, then P1-P5;
  H5 accounts and the M18/M19 deploy; H2, H3, H4, H6 and the demo video; Docker builds, gated weights,
  external datasets and VLM API spend.
- **After this batch:** the PLAN has no autonomous work left that doesn't need the photos or the human items.

## 2026-11-25: Gate G4 (learning helps), v3 vs v2 on Fuji-SfM — open (owner: Shreev, decision)
- **Recommendation: G4 not met on Fuji-SfM. Keep v3 out of the default path.** G4 asks for v3 to beat v2 on
  association F1 on Fuji-SfM and on own captures. v3 does not on Fuji; there are no own captures.
- Association F1, v3 minus v2, on slices where both are defined (per-tree mean, 95% bootstrap CI over trees):
  k=3 -0.36 [-0.68, -0.08] (5 slices); k=5 0.00 (2 slices, uninformative); k=10 -0.32 [-0.61, -0.06] (7 slices,
  6 trees); k=20 -0.61 [-0.71, -0.50] (13 slices, 7 trees). These are small subsets of the 16 slices per k.
- Count MAE, v3 minus v2, all 16 slices per k (8 trees): k=3 -1.7 [-3.7, -0.3]; k=5 +2.4 [0.1, 4.7];
  k=10 +25.5 [9.8, 40.2]; k=20 +47.9 [-1.5, 107.6]. Slices where v3's error is lower / equal / higher: 5/8/3,
  2/9/5, 3/2/11, 5/0/11. No multiple-comparison correction.
- The one gain (k=3 MAE) comes with lower F1; v3 merges little and the pipeline under-counts there on average,
  so it is not evidence of better matching.
- v3 is the `v001` checkpoint trained on synthetic data only. A sim-to-real gap is a likely cause but was not
  tested. PLAN §21 fallback: improve randomization or fine-tune (at least 3 seeds), and if it still fails,
  report it and keep v2 as default. Whether to spend on the fine-tune ablation is the owner's call.
- Evidence: `docs/RESULTS_FUJI.md`, `results/bench.csv` (rows from `ec31df2`, dirty tree; see DEVIATIONS).

## Open items carried from earlier audit snapshots — open (owner: Shreev)
Items from the resolved snapshots that no other open section above lists.
- **Phase 0 and captures:** gates G0/G1; the G2 foliage and easy captures; identity labels on 3-5 scenes; the
  `TODO: verify` full-paper reads in `docs/RELATED_WORK.md`.
- **Studies and release:** the pilot, the human baseline study, HF uploads and releases, the paper venue.
- **Accounts and services:** a real Postgres (`COUNTONCE_PG_URL`), the OTLP endpoint and token, the cloud GPU
  worker and cold-start measurements, cost rates (`cost_per_hour`), API keys, spend cap and prompt approval for the
  frontier-VLM baseline.
- **Weights and data:** face and plate detector weights for privacy blurring; the FSC-147, WGISD, MinneApple,
  AppleGrowthVision and video dataset downloads with license checks; the C-DOG, CountVid and DG-Net baselines.
- **Interactive GPU / Docker:** Kubric/BlenderProc rendering, the worker image build, Triton and FP8/NVFP4, the
  Track F profile measurements, a full-scale v3 training run and model-registry promotion on real data.
- **Runners and tools:** register the self-hosted golden GPU runner and pick 5 golden scenes; install the `mcp`
  extra and register the server in a client.
- **Environment:** resolved 2026-11-25. CI now runs both Python jobs on a 3.11 + 3.12 matrix, so the 3.12 `.venv` is covered; `uv lock --check` passes (lockfile unchanged).

## Overnight tasks left `[!]` — open (owner: orchestrator / Shreev, to re-queue)
- **M5b** (tune v1/v2/sync on synthetic validation, re-run v3) has a WIP commit only (`7427ba3`); re-queued as
  M5b-1 and M5b-2. Sync and v3 on Fuji held-out trees is finished (see G4 below).
- Orchestrator settings suggested by earlier audits: skip a task after 2 consecutive gate logs, and raise the
  turn cap for GPU tasks or split them.

## 2026-11-25: Nineteenth tech-lead audit — open (owner: Shreev)
- Audit state at `5d08ec8`: `ruff check .` clean; `pytest -m "not slow and not gpu"` gives 1097 passed, 26 skipped
  (Postgres without `COUNTONCE_PG_URL`, `pycolmap` not in `.venv`), 1 xfail (the M21 `CLAUDE.md` test), 16 warnings.
- **Bug found:** the 16 warnings are `DeprecationWarning: ... multi-threaded, use of fork() may lead to deadlocks`
  from `bench/synth_component.py:406`, which builds its pool with `mp.get_context("fork")`. Queued first.
- **Correction to the eighteenth audit's "no autonomous work left":** several PLAN items run on Fuji-SfM and public
  weights without photos or accounts. Queued in order: COLMAP-lifting baseline (§9.3 #4; `pycolmap` 4.2.1 is in
  `.venv-gpu`), a re-implemented C-DOG baseline and experiment E4 (§9.3 #5; no repo licence, so from the paper),
  real-data ablations on Fuji (§9.6 list; only synthetic ablations exist), order-invariance on the test trees and
  for v3 plus a re-run-VGGT-per-permutation variant (§0.6 row note), full reads of the six related-work papers
  still marked "not read in full" (§0.6 row), experiment E1 tracker side with SAM 2.1 and ByteTrack on Fuji, and
  Lighthouse on `/jobs/[id]` and `/s/[token]` (§0.6 product row note).
- **Checked and not queued:** oracle-geometry failure sources on Fuji (no dataset cameras or depth; a COLMAP
  reference would be another estimate, not an oracle); Strong-tier scaffolding (PLAN §4 rules 9-11 and §0.1 rule 2
  until the Core rows are done); the v3 fine-tune ablation from the G4 fallback (owner's call, below).
- **GPU tasks and the 25-minute session cap:** every queued GPU run must launch detached and resumable and leave a
  GATES note with PID and row count if still running, so a cap hit is not mistaken for a gate.
- **`TASKS_OVERNIGHT.md` stays gitignored** (M21, §0.1 rule 6). The audit updated it locally and did not
  force-add it; only this file is committed.
- **Still yours (human only), unchanged:** G3 decision; G4 decision and whether to fund the v3 fine-tune ablation
  (≥ 3 seeds); the M21 `CLAUDE.md` untrack, then push and check hosted CI; H1 capture day, then P1-P5; H5 accounts
  and the M18/M19 deploy plus the live URL in the README; H2, H3, H4, H6 and the demo video; Docker builds, gated
  weights (CountGD/CountGD++, VGGT-Ω, VGG-T³), CountVid/DG-Net and the video datasets (E2, E3), OneScene-Bench
  images (E5), frontier-VLM API spend.

## Fuji window alignment leaves rotation unconstrained; COLMAP test run not launched (CODE FIXED 2026-11-26, ROWS STALE)

**Update 2026-11-26:** the alignment code is fixed (rotation from camera orientations, 30 degree
median rotation gate in `check_alignment`, xfail removed). Cached VGGT windows replayed on CPU
(median rotation error, degrees): Tree04 east k=3/5/10 = 1.0 / 6.9 / 10.2 (was 78 / 152 / 26).
Tree02 west k=5 is now rejected (`ChunkAlignmentError`, negative scale from the camera centres):
once the orientations are respected, the window's centres run against the pseudo-pose path, so
that side's pseudo-poses (or the window reconstruction) still need checking.

**Still open:** every existing Fuji row and the frozen thresholds predate the fix. They were not
rerun and `fc.PROTOCOL` is still `fuji_core_v2`. Before writing any new Fuji row: bump
`fc.PROTOCOL`, check the pseudo-poses, make the VGGT path in `scripts/run_fuji_core.py` record
alignment rejections as `status=failed`, re-tune on the training trees and rerun. The text below
describes the state before the fix.

**Affects:** every Fuji row in `results/bench.csv` (VGGT v1/v2/sync/v3 and baselines), the frozen
thresholds in `configs/fuji_core.yaml` (tuned under the same alignment), `docs/RESULTS_FUJI*.md`.

**Cause:** `align_chunk` uses only camera centres for three or more views. Overview pseudo-poses
interpolate centres linearly (stride 3), so short windows are exactly collinear and Umeyama's
rotation about that line is arbitrary.

**Measured** (cached VGGT windows, median camera rotation error against the pseudo-poses, degrees):

| window | current alignment | centres + axis tips | centre singular values |
|---|---|---|---|
| Tree04 east k=3 | 78.2 | 10.4 | 0.11, 0, 0 |
| Tree04 east k=5 | 152.0 | 15.1 | 0.179, 0.042, 0 |
| Tree04 east k=10 | 26.1 | 14.9 | 0.243, 0.218, 0.02 |
| Tree02 west k=5 | 156.3 | 81.3 | 0.267, 0.023, 0 |

A COLMAP window on Tree04 east k=3 registered 3/3 views and scored pred 0 against gt 100 (smoke
run on a temporary CSV). Its error was 103 degrees. Sparse lifting also rejects many detections
(no triangulated point in the box centre), so the alignment is not the only cause of low counts.

**Done:** `--backbone colmap`, the report section and tests are committed. The 128-slice run was
**not** launched (no PID, 0 COLMAP rows in `results/bench.csv`): COLMAP would be scored against
GT built in a differently rotated frame, so the comparison would be meaningless.

**Next (owner or a new task):**
1. Fix the window alignment using camera orientations. Axis tips alone are not enough (81 degrees
   remains on Tree02 west), so also check the pseudo-poses themselves, and gate on rotation error
   in `check_alignment`. The strict xfail in `tests/test_fuji_colmap.py` must then pass.
2. Bump `fc.PROTOCOL`, re-tune on the training trees, rerun all VGGT test rows.
3. Then run (detached, resumable; roughly 5-15 s per window, not measured at k=20):
   `PYTHONPATH=. setsid nohup .venv-gpu/bin/python -u scripts/run_fuji_core.py bench --split test --backbone colmap --budget-min 600 > runs/fuji_core/test_colmap.log 2>&1 &`
   and `python -m bench.fuji_report`.

**Re-check (2026-11-25, retry of the same task after a rate limit): still OPEN.** No alignment fix
has landed: the strict xfail still fails as expected, `results/bench.csv` has 0 `_colmap` rows and no
`run_fuji_core.py bench` process is running. The COLMAP task is **not done** and was not launched.
`ruff check .` is clean; `pytest -m "not slow and not gpu"` (CUDA hidden): 1104 passed, 26 skipped,
2 xfailed. The measurements in the table above were not repeated.

- **Hold until the alignment is fixed:** the queued C-DOG/E4, real-data ablation, test-tree
  order-invariance and E1 tracker tasks use the same Fuji windows. Any of them that scores against
  window GT would add rows that need re-running.
- **README is missing the warning:** its "Measured results on real trees" section still quotes the
  affected numbers. `docs/RESULTS_FUJI.md` carries the "Known problem" section; the README does not.

**Re-check #2 (2026-11-25, third attempt of the COLMAP task): still OPEN.** Alignment fix has not landed,
`results/bench.csv` has 0 `_colmap` rows, and no `run_fuji_core.py bench` process is running (only the
orchestrator's own session matched `pgrep`). No code changed; the 128-slice run was not launched. Task left unticked.

**Re-check #3 (2026-11-25, fourth attempt of the COLMAP task): still OPEN.** No commit since
re-check #2 touches the alignment, the strict xfail still fails as expected, `results/bench.csv` has 0
`_colmap` rows and no bench process is running. Not launched; task left unticked. Re-queuing this task
alone cannot succeed: queue the alignment fix (steps 1 and 2 above) ahead of it.
`ruff check .` clean; `pytest -m "not slow and not gpu"`: 1104 passed, 26 skipped, 2 xfailed.

**Re-check #4 (2026-11-25, fifth attempt of the COLMAP task): still OPEN.** No change to the alignment
code since f2d08ac, `results/bench.csv` has 0 `_colmap` rows, no bench process is running. Not launched;
task left unticked. The 128-slice run would be scored in a wrongly rotated GT frame; fix alignment first
(steps 1-2 above).

## Fuji COLMAP test-split run in progress (OPEN, 2026-11-25)

**Do not start a second copy.** Launched detached (setsid) from the main checkout; PID 1969296, 39 of 64
`countonce_v2_colmap` rows in `results/bench.csv` when this was written (0 with status `error`). The
split has 64 windows, not 128. Log: `runs/fuji_core/test_colmap.log`; `runs/fuji_core/test_colmap.done`
holds the exit code when it ends. k=10 windows took about 50-80 s each; k=20 is not yet timed.

- This supersedes the "not launched" status above: COLMAP is now placed in the VGGT window's frame
  (DEVIATIONS). The VGGT alignment bug itself is **still open**, so all rows still need a rerun after it.
- So far: k=3 and k=5 each have 14/16 registration failures (`no_model`).
- The rows were produced from a dirty tree (the code of the commit that adds this note).
- While it runs, a full pytest in this checkout errors in the `results/` write guard; test in a copy.

**When it has ended:** if it died, rerun the same command (it skips finished slices):
`PYTHONPATH=. setsid nohup .venv-gpu/bin/python -u scripts/run_fuji_core.py bench --split test --backbone colmap --budget-min 600 > runs/fuji_core/test_colmap.log 2>&1 &`
Then run `python -m bench.fuji_report`, commit the report and summary CSV, and tick the task once
there are 64 ok-or-failed rows.

**Status check (2026-11-25 23:31, sixth session on this task):** run still going, PID 1969296, 42 of 64
`countonce_v2_colmap` rows, no `.done` file. No second copy started, no code changed. Task left unticked;
when it ends, follow "When it has ended" above (report, commit, tick).

**Status check (2026-11-25 23:51, seventh session on this task):** run still going, PID 1969296, 51 of 64
`countonce_v2_colmap` rows, no `.done` file; no second copy started. All 16 k=10 windows are finished (0
registration failures), so the report now has the k=10 row; k=20 stays TODO. k=20 windows take about
2.5 min each, so expect the run to end around 00:25. Task left unticked.

**Re-queue note:** a session after the run ends only needs `python -m bench.fuji_report`, a commit and the
tick. "128 test slices" in the task is 64 windows under the current protocol (8 trees x 2 sides x 4 k);
the 128 `countonce_v2` test rows include 64 from the superseded v1 protocol.

**Status check (2026-11-25 23:55, eighth session on this task):** run still going, PID 1969296, 51 of 64
`countonce_v2_colmap` rows, no `.done` file; no second copy started, no code changed. Task left unticked;
when it ends, follow "When it has ended" above (report, commit, tick).

**Resume (2026-11-26 00:58, ninth session): run in progress again, do not start a second copy.** The
first run was stopped by SIGTERM at 51 of 64 rows (`test_colmap.done` held `exit=143`; log kept as
`runs/fuji_core/test_colmap.run1.log`). The remaining k=20 windows were relaunched detached,
**PID 2086810**, 52 of 64 rows at the time of writing, at a few minutes per window. It runs from the
worktree `~/countonce_prefix` (pre-fix commit `df5a7c8`, see DEVIATIONS) and appends
to the main checkout's `results/bench.csv`; do not remove that worktree while the PID is alive. A
copy of the CSV from before the relaunch is `runs/fuji_core/bench.before_colmap_resume.csv`.
While it runs, test in a clone (the `results/` write guard).

When `runs/fuji_core/test_colmap.done` says `exit=0` and there are 64 ok-or-failed rows:
`.venv/bin/python -m bench.fuji_report`, commit, tick the task, then
`git worktree remove --force ~/countonce_prefix` (its `data`, `runs` and `weights`
are symlinks; only the links go). If it died, rerun from inside that worktree (finished slices are
skipped):
`PYTHONPATH=. setsid nohup ~/countonce/.venv-gpu/bin/python -u scripts/run_fuji_core.py bench --split test --backbone colmap --budget-min 600 --csv ~/countonce/results/bench.csv > ~/countonce/runs/fuji_core/test_colmap.log 2>&1 &`

**Status check (2026-11-26, tenth session on this task):** run still going, PID 2086810, 53 of 64
`countonce_v2_colmap` rows (k=20 windows remain), no `.done` file; no second copy started, no code
changed. Task left unticked; when `test_colmap.done` says `exit=0`, follow "Resume" above
(report, commit, tick, remove the worktree).

**Status check (2026-11-26 01:06, eleventh session on this task):** run still going, PID 2086810, 55 of 64
`countonce_v2_colmap` rows, no `.done` file; no second copy started. The rows so far have unique
windows that all match a VGGT v2 window, with equal GT on every ok row. Remaining windows are all
k=20 at about 3 min each. Task left unticked; **do not re-queue it before the `.done` file exists**,
then follow "Resume" above. Also replaced personal home paths in this file with `~` (the hygiene
test failed on them).

**Status check (2026-11-26 01:07, twelfth session on this task):** run still going, PID 2086810, 55 of 64
`countonce_v2_colmap` rows, no `.done` file; no second copy started, no code changed. Task left unticked;
when `test_colmap.done` says `exit=0`, follow "Resume" above (report, commit, tick, remove the worktree).

**Status check (2026-11-26 01:14, thirteenth session on this task):** run still going, PID 2086810, 57 of 64
`countonce_v2_colmap` rows (all k=3/5/10 done, only k=20 windows left), no `.done` file; no second copy
started. ruff clean; fast tests in a clone: 1101 passed, 31 skipped, 1 xfailed. All 28 failed rows so far
are `ReconAdaptError: ... no_model`. Task left unticked; follow "Resume" above once `test_colmap.done`
says `exit=0`.

**Status check (2026-11-26 01:26, fourteenth session on this task):** run still going, PID 2086810, 60 of 64
`countonce_v2_colmap` rows (only k=20 windows left), no `.done` file; no second copy started, no code
changed. Task left unticked; when `test_colmap.done` says `exit=0`, follow "Resume" above
(report, commit, tick, remove the worktree).

**Resolved (2026-11-26):** the run finished (`exit=0`), 64 of 64 rows (36 ok, 28 failed `no_model`).
The report and docs are updated, the task is ticked and the `countonce_prefix` worktree is removed.
The "Resume" steps above are done. Still open: the joint rerun of all Fuji rows after the alignment fix.

## Real-data Fuji ablations: BLOCKED on the joint rerun (2026-11-26)

Not started; no code changed, no rows added. Task left unticked.

- **Why:** every `countonce_v2` row in `results/bench.csv` (protocol `fuji_core_v2`) and the frozen
  thresholds in `configs/fuji_core.yaml` predate the window-alignment rotation fix (see the
  "Next" note in the handoff and DEVIATIONS). The task needs *paired* differences against the
  frozen v2. Ablation rows scored with the fixed alignment against stale v2 rows would pair two
  different GT frames. The cached chunked reconstructions are also pre-fix, so "reuse cached
  reconstructions" would reuse misaligned chunks.
- **Also:** `scripts/tune_fuji_cdog.py` (PID 2130274) and its `run_fuji_core.py` child were using the
  GPU and the same `runs/fuji_core/cache` when this session started; a second writer is unsafe.
- **Resume (in order):** (1) bump `fc.PROTOCOL`, record VGGT alignment rejections as `failed`;
  (2) invalidate/recompute the chunked recon cache; (3) re-tune on val and refreeze
  `configs/fuji_core.yaml`; (4) rerun v2 on the test trees; (5) then add `--ablation` to
  `scripts/run_fuji_core.py` (flip one `Config` switch from the frozen v2, method
  `countonce_v2__<ablation>`, k=10 only, masks last) and run the 64 rows.

### Retry (2026-11-26): still BLOCKED; `--ablation` option added, 0 of 64 rows

- Block unchanged: `fc.PROTOCOL` is `fuji_core_v2`, v2 not rerun, and the C-DOG tuning job
  (PID 2130274) was still running on the shared cache. No benchmark was launched.
- Added: `scripts/run_fuji_core.py bench --split test --ks 10 --ablation
  {no_cannot_link,no_hallucination_filter,sam_masks}`. It exits while the protocol is stale
  (`fc.STALE_PROTOCOLS`). Unit-tested for arguments and overrides only; the run path has never
  executed.
- **Appearance ablation needs code first.** No caller passes `DinoV2Extractor` to
  `V2Associator` and GroundingDINO sets no `Detection.feature`, so frozen v2 uses no appearance
  and `appearance=False` is a no-op. Wire the extractor into the pipeline, then compare
  "with DINOv2" against frozen v2 (this adds the feature rather than removing it). DINOv2 weights
  were not in the local HF cache. So the full task is 64 rows only after that; 48 are ready now.
- **Correction to resume step (2):** k=10 windows are a single chunk (`chunked.py`,
  `len(frames) <= chunk_size`), so their cached reconstructions do not depend on the alignment
  fix. The overview reconstructions are stitched, so `overview --force` is needed to rebuild the
  pseudo-poses. k=20 windows are also single-chunk.

### Retry 2 (2026-11-26 ~02:00): still BLOCKED, 0 of 64 rows, nothing changed

- `fc.PROTOCOL` is still `fuji_core_v2` (in `STALE_PROTOCOLS`); v2 has not been rerun under the alignment-fix protocol, so paired deltas would be invalid.
- C-DOG tuning (PID 2130274, child `run_fuji_core.py` on val) is still using the GPU and the shared `runs/fuji_core/cache`.
- Appearance ablation still needs DINOv2 wired into the pipeline. Resume order above is unchanged.

### Third attempt (2026-11-26 ~02:00): still BLOCKED; appearance switch wired, 0 of 64 rows

- Block unchanged: `fc.PROTOCOL` is `fuji_core_v2`, v2 has not been rerun, and the C-DOG tuning job
  was still running on the GPU and the shared cache. No benchmark was launched.
- The appearance code gap above is closed: `--ablation with_appearance` sets
  `Config.appearance_model: dinov2_vits14` (default None, so frozen v2 is unchanged). Four switches
  x 16 windows now gives the 64 rows. Tested with a fake extractor only: the DINOv2 weights have
  not been loaded and the ablation run path has never executed.
- **Owner/orchestrator action:** `TASKS_OVERNIGHT.md` has no open task for the joint rerun, so
  re-queuing this one will keep blocking. Queue the rerun first (resume steps 1-4 above, plus
  `overview --force`), after which
  this task runs as written (a new protocol name passes `check_ablation_request`).
- Alternative, not taken: run the ablations from a pre-fix worktree, as the COLMAP resume did.
  Deltas would pair correctly but sit in the known-wrong GT frame and need a second run.


### Fourth attempt (2026-11-26): still BLOCKED, 0 of 64 rows, nothing changed

- `fc.PROTOCOL` is still `fuji_core_v2` (in `STALE_PROTOCOLS`); no joint v2 rerun exists in
  `TASKS_OVERNIGHT.md` or in `results/bench.csv`. `--ablation` refuses to run, correctly.
- No code or rows changed. Queue the joint rerun (resume steps 1-4 plus `overview --force`) before
  re-queuing this task.

### Fifth attempt (2026-11-26 ~02:05): still BLOCKED, 0 of 64 rows

- Same block: `fc.PROTOCOL` is `fuji_core_v2`, no newer-protocol rows exist, and no open task does
  the joint rerun. The C-DOG tuning job was still using the shared `runs/fuji_core` cache and
  overview poses, which `overview --force` would overwrite.
- New: `DinoV2Extractor` ran on CPU with the real `dinov2_vits14` weights (now in the torch hub
  cache) on two crops of one Fuji image, output shape (2, 384), finite. The ablation run path
  itself has still never executed.
- **Proposed line for `TASKS_OVERNIGHT.md`, above the ablation task (owner decides; not added):**
  "Joint Fuji v2 rerun after the window-alignment fix: after any running Fuji job ends, bump
  `fc.PROTOCOL`, run `overview --force`, re-choose thresholds on the training-split trees, rerun
  every Fuji test method (v1, v2, baselines, sync, v3, COLMAP) detached and resumable across
  sessions, rebuild the reports and remove the 'unreliable' note only for rerun tables."

## 2026-11-26: Twentieth tech-lead audit — open (owner: Shreev / orchestrator)

- **Checks:** `ruff check .` clean. `pytest -m "not slow and not gpu"`: 1149 passed, 26 skipped,
  1 xfailed, **1 failed** (`test_ci_workflow.py::test_full_cpu_installs_every_extra_that_importorskip_needs`:
  `transformers` is not mapped to an extra after the E1 WIP commit). Queued as the first new task.
- **Why four Fuji tasks are `[!]`:** C-DOG/E4, real-data ablations, test-tree order invariance and E1
  all score against the overview GT frame, which predates the window-alignment fix. No task did the
  joint rerun, even though five ablation attempts proposed one. It is now queued (part 1: protocol bump,
  `overview --force`, re-tune and rerun v2; part 2: every other method, C-DOG test, reports). The four
  `[!]` lines are superseded by new `[ ]` lines that depend on part 1; **don't re-queue the old `[!]`
  lines.** No Fuji or GPU job was running at audit time (C-DOG tuning finished, `tune_cdog.done` exit=0).
- **Partial work kept:** E1 has 769 test rows (`results/e1_tracker.csv`, pre-fix GT) and
  `scripts/report_e1.py` but no results doc; Lighthouse on `/jobs/[id]` and `/s/[token]` has a runner
  script (`web/scripts/lighthouse-pages.mjs`) but no measured medians.
- **Also queued:** an oracle-camera geometry arm on Fuji, to split geometry from association error
  (§0.6 Core row), if the dataset ships per-image cameras.
- **Human-only, not queued (unchanged):** G3 and G4 decisions (refreshed evidence after the rerun);
  `git rm --cached CLAUDE.md` and push so hosted CI runs (M21); Google OAuth client, Vercel/R2/Neon
  accounts and deploys (H5, M18-M20); capture day and hand counts (H1, unlocks P1-P5 and the own-scene
  §0.6 rows); frontend review on a phone (H2); interviews (H3); professor meeting (H4); the demo video;
  the CountGD weights; a scratch Postgres for the 21 skipped contract tests (`COUNTONCE_PG_URL`).
- **Orchestrator note:** the joint rerun runs for hours on the 8 GB GPU. The tasks are written to wait up to
  15 minutes, then log progress and exit. Expect status-only sessions until part 1's `.done` file exists.
  The Lighthouse task comes before part 2 because it uses only the CPU.

## Joint Fuji v3 rerun, part 1: IN PROGRESS (2026-11-26 05:25)

- Done: `fc.PROTOCOL` = `fuji_core_v3` (v2 stays in `STALE_PROTOCOLS`, old rows untouched);
  `run_fuji_core.py` records a window whose VGGT chunk alignment/rotation gate fails as `failed`
  rows for all its methods (`group()` wraps `_group()`). Overview rebuilt for both sides after moving
  the two stale 97-frame stitched recons to `runs/fuji_core/cache/recon_prefix_stale/` (the outer
  cache key has no code version, so `--force` alone reused the pre-fix stitch). Old overview JSONs in
  `runs/fuji_core/pre_v3/`. West `cam_y_monotonic_frac` fell 0.86 -> 0.54 (east rose 0.67 -> 0.85); watch the west windows.
- Running (detached): `scripts/tune_fuji_v3.sh` (log `runs/fuji_core/v3_driver.log`): 12-cell val
  grid -> `results/fuji_tune3_s*_k*.csv`, `.done` = `runs/fuji_core/tune_v3.done`. It then WAITS for
  `runs/fuji_core/freeze_v3.ok` and runs the test benchmark (k=3/5/10/20, v1+v2+baselines) to
  `runs/fuji_core/test_v3.done`.
- **Next session:** wait/poll (until-loop <=15 min) for `tune_v3.done`; pick the (score, merge_k)
  with lowest mean absolute v1 count error over complete 12-row cells (same rule as the
  `configs/fuji_core.yaml` header), rewrite that file, record old (0.2, 0.3) vs new in DEVIATIONS,
  `touch runs/fuji_core/freeze_v3.ok`. Then wait for `test_v3.done`, check 64 `countonce_v2` rows with
  protocol `fuji_core_v3`, run `bench.fuji_report`, write the DEVIATIONS movement note, tick the task.

### Joint Fuji v3 rerun, part 1: progress (2026-11-26 05:43), test run still going

- Tuning done, `configs/fuji_core.yaml` refrozen (0.2, 0.5), `freeze_v3.ok` touched (DEVIATIONS).
- Test run is live under `scripts/tune_fuji_v3.sh` (setsid; log `runs/fuji_core/test_v3.log`), about
  50 s per window, 6 of 64 v2 windows at 05:41. Do not start a second writer.
- **Remaining:** wait for `runs/fuji_core/test_v3.done`; check 64 `countonce_v2` rows (ok or failed)
  with protocol `fuji_core_v3`; `python -m bench.fuji_report` (it rewrites docs/RESULTS_FUJI.md from v3
  rows only, so sync/v3/COLMAP cells become TODO until part 2; mark `docs/RESULTS_FUJI_ANALYSIS.md` as
  describing v2 rows and keep the 'unreliable' wording); add test-tree old vs new to DEVIATIONS; commit
  `results/bench.csv`; tick the task.
- **Check before trusting or running part 2:** the GT frame looks suspect. 7 of 12 val windows have
  GT = 0, and test window Tree01 east k=5 has GT 0 with 85 predicted apples. Compare GT=0 counts across
  all 64 windows against the v2 rows and inspect the overview registration.

### Joint Fuji v3 rerun, part 1: status (2026-11-26 05:52)

- Re-entered; the test run (`run_fuji_core.py bench --split test`, started 05:36 under `tune_fuji_v3.sh`) is
  still live and `test_v3.done` does not exist. Not starting a second writer; task left UNTICKED.
- Progress: Tree04 west reached in `runs/fuji_core/test_v3.log`. Follow the "Remaining" list in the 05:43
  entry once `test_v3.done` appears.

### Joint Fuji v3 rerun, part 1: status (2026-11-26 06:07): run unfinished, **v3 west rows are invalid**

- `test_v3.done` absent after a ~10 min wait; the run was still live (at Tree06 k=20). No second
  writer was started. Task left UNTICKED. `bench.fuji_report` not run.
- **Blocker (new):** the rebuilt **west** overview is degenerate. West Tree01-Tree06 all get the same
  window (side-local start 259 at k=10, 262 at k=5), and `countonce_v2` predicts the same count for
  different trees (64 at k=10, 52 at k=5; GT 0). `window_for_tree` clamps every tree to the side's end,
  so these are not per-tree results. East windows do advance with the tree (0, 5, 30, 62, 90, ...).
- Evidence (`runs/fuji_core/overview_west.json` vs `pre_v3/`): `cam_y_monotonic_frac` 0.86 -> 0.54,
  scale 3.98 -> 1.49, `inlier_frac` 0.20 -> 0.18, candidate 3 -> 16. The cause of the bad
  registration is not diagnosed. East monotonic fraction is 0.85.
- Also seen: at 05:56, 11 of 42 v3 v2 rows were `failed` (those inspected: `ChunkAlignmentError`, k=3).
- **Consequence:** do not report v3 numbers or start part 2 (other methods, ablations, order
  invariance, E1), which all score against this frame. Row count 64 alone does not meet "done".
  The val tuning behind the refrozen (0.2, 0.5) uses the same frames, so treat it as suspect too.
- **Next (recommended):** diagnose the west overview registration (`overview` subcommand); add a
  validity gate that fails when trees collapse onto one window or camera y is not near-monotonic
  (set the limit a priori); then bump to `fuji_core_v4`, rebuild, re-tune and rerun. Keep v3 rows.
- Tests during the live run: ruff clean; 1150 passed, 26 skipped, 1 xfailed, 1 teardown error from the
  write guard because the benchmark was appending to `results/bench.csv`.

- Re-entered 2026-11-26 06:10: the Fuji test run (PID 2266684, Tree07 east k=20 in `test_v3.log`) is still live and `test_v3.done` is absent. No second writer started; task left UNTICKED. See the 06:07 entry for the west-frame blocker.

### Joint Fuji v3 rerun, part 1: finished, results NOT usable (2026-11-26 06:19)

- `test_v3.done` written; 64 `countonce_v2` rows under `fuji_core_v3` (53 ok, 11 failed). Report runs on
  them (scratch root only; see DEVIATIONS). Part 1 ticked as specified.
- **Still blocked:** the west overview frame is degenerate (06:07 entry, confirmed on the full run).
  Part 2 and the ablation re-run are marked `[!]` in `TASKS_OVERNIGHT.md`.
- **Proposed next task:** diagnose the west `overview` registration; add an a-priori validity gate
  (fail if trees collapse onto one window or camera y is far from monotonic); bump to `fuji_core_v4`,
  rebuild both overviews, re-tune on training trees, rerun v2. Keep v2 and v3 rows. Then re-queue part 2.

## Experiment E1 tracker side, finish: BLOCKED on the Fuji GT frame (2026-11-26 ~06:45)

- **Block:** the `fuji_core_v3` west overview is still degenerate (06:07 and 06:19 entries). Rechecked in
  `results/bench.csv`: west Tree01-Tree06 at k=10 all give v2 pred 64, GT 0; `overview_west.json` has
  `cam_y_monotonic_frac` 0.54. E1's GT and ROI come from these pseudo-poses, so re-preparing and
  re-scoring would produce invalid errors. Part 1 is ticked, but its results are marked not usable.
- **Not done:** no rows moved, no windows prepared, no tracker run, no `docs/RESULTS_E1.md`,
  `docs/RELATED_WORK.md` unchanged. An east-only report was not made: the east frame is unverified.
- **Needed first:** the task proposed in the 06:19 entry (diagnose the west overview, add a validity gate,
  `fuji_core_v4`, re-tune, rerun v2/v1). Then re-queue this task against `fuji_core_v4`. The
  order-invariance and oracle-geometry tasks queued after it use the same dataset frames; check them too.
- **Trap for the next E1 run:** `runs/fuji_core/e1/*.json` (76 files) predate the v3 overview rebuild, and
  `run_e1_tracker.py prepare` skips existing files. Move that directory aside before `prepare`, as well
  as moving `results/e1_tracker.csv` to `results/e1_tracker.pre_alignfix.csv` (`run` skips existing keys).

## Oracle geometry on Fuji: BLOCKED, the dataset ships no cameras (2026-11-26)

- **Wanted:** an `oracle_cameras` arm in the M6 harness (same cached real detections, dataset cameras, no
  VGGT), to split the Fuji count error into detection / geometry / association.
- **Why it can't run:** the download has no per-image cameras. `2-SfM-set/` holds only
  `raw_images_east_side/*.JPG` (291) and `raw_images_west_side/*.JPG` (291). `3-3D_data/` holds only
  `Fuji_apple_trees_point_cloud.txt`, `readme.txt` and the per-apple `TreeNN-annotations_NNNNNN.txt` files
  (433 training, 1022 test). `1-Mask-set/` holds crops of 12 frames with 2D masks. No pose, calibration,
  depth or project file anywhere; EXIF has focal length but no GPS or orientation. Full listing: DEVIATIONS,
  "Fuji-SfM per-image data check".
- **Not done, on purpose:** no proxy cameras, no harness change, no new run, `docs/RESULTS_FUJI.md`
  unchanged (it already says geometry is not separated). The §0.6 note is narrowed.
- **Consequence:** the "duplicates" left with oracle detections mix reconstruction and association error.
  The existing k=10 decomposition also predates the window-alignment fix.
- **To unblock:** either ask the Fuji-SfM authors for the photogrammetry camera export (human, optional), or
  measure the geometry share on data with true cameras, e.g. rendered synthetic scenes (P6).

## R1 real demo scenes: BLOCKED, no CUDA GPU in this session (2026-12-08)

- **Wanted:** real-photo `result.json` demo scenes (FruitNeRF real / Fuji-SfM) built with the v2 pipeline
  (`scripts/build_demo.py --real`, GroundingDINO + VGGT) and wired into `web/public/demo/`.
- **Why it can't run:** `nvidia-smi` fails (NVML init), `torch.cuda.is_available()` is False (torch 2.15.0+cpu).
  The VGGT wrapper moves the model and inputs to `"cuda"` unconditionally. The CPU stand-ins (`color_blob`,
  `fixture`) only work on synthetic scenes and would not be real results, so no real-photo assets were built.
- **Not done, on purpose:** no download of the 19 GB FruitNeRF archive (nothing could consume it), no fake or
  stand-in `result.json` on real photos, `web/public/demo/` unchanged (still the synthetic `tiny` scene).
- **To unblock:** on a GPU host (or the Modal L4 worker), run
  `scripts/fetch_real_demo_scenes.py --scene <tree> --max-images 40`, then
  `PYTHONPATH=. .venv/bin/python scripts/build_demo.py --real --scene ID=DIR:PROMPT`, then
  `scripts/build_demo.py --check` and `npm run build` in `web/`. Weights are already in the HF cache.

## T1 Fuji-SfM re-evaluation and calibration: BLOCKED, no CUDA GPU in this session (2026-12-08)

- **Wanted:** re-run the Fuji-SfM evaluation and threshold calibration for v2 with the F1 pose-based alignment
  (and retrain/evaluate v3 if it fits 8 GB), then update `results/`, `docs/STATUS.md`, `docs/RESULTS_FUJI_ANALYSIS.md`.
- **Why it can't run:** `nvidia-smi` fails and torch is CPU-only (`torch.cuda.is_available()` False). The first
  step, `PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py overview --sides west`, fails in
  `VGGTWrapper.__init__` (`pick_autocast_dtype` -> `torch.cuda.get_device_capability`:
  "Torch not compiled with CUDA enabled"). The degenerate west overview (see the 2026-11-26 06:07 entry) can only be
  rebuilt with a VGGT forward pass, and every window needs a fresh recon after it, so nothing can be re-scored on CPU.
- **Not done, on purpose:** no re-run, no new rows in `results/bench.csv`, `docs/STATUS.md` and
  `docs/RESULTS_FUJI_ANALYSIS.md` unchanged (no numbers fabricated). `overview_west.json` is untouched.
- **To unblock (GPU host, 8 GB is enough for k<=20 windows):** move `runs/fuji_core/e1/` and `results/e1_tracker.csv`
  aside; `overview --sides west --force`; check `cam_rot_deg` / `cam_y_monotonic_frac` pass the validity gate; then
  `run_fuji_core.py bench` under a new protocol tag, `scripts/tune_fuji_core.py` on val only, and
  `scripts/tune_fuji_v3.sh` for v3; regenerate via `bench/fuji_report.py`.

## D1 real-photo demo gallery: BLOCKED, no CUDA GPU in this session (2026-12-08)

- **Wanted:** 2-3 real multi-view scenes (Fuji-SfM or a small FruitNeRF subset via `scripts/fetch_real_demo_scenes.py`),
  run through v2 to produce `result.json` + thumbnails, wired into the homepage and `/demo/`.
- **Why it can't run:** same as R1. `nvidia-smi` fails and torch is CPU-only; the VGGT wrapper requires CUDA.
  Without a real v2 run, any `result.json` on real photos would be fabricated, so none was written. `web/public/demo/`
  and `web/` are unchanged (synthetic `tiny` only).
- **To unblock:** on a GPU host, `scripts/fetch_real_demo_scenes.py --scene <tree> --max-images 40`, then
  `PYTHONPATH=. .venv/bin/python scripts/build_demo.py --real --scene ID=DIR:PROMPT`, `scripts/build_demo.py --check`,
  then wire the manifest into the homepage/`/demo/` and run `npm run build` in `web/`. Shares steps with R1.

## R1 joint Fuji rerun after the alignment fix: BLOCKED (2026-12-08)

- **Wanted:** bump `fc.PROTOCOL`, `overview --force`, re-tune on training trees, rerun v1/v2/sync/v3 and
  Sum/Max/Median on test trees for k=3,5,10,20, then rebuild reports and the site.
- **Why it can't run here:** `nvidia-smi` now sees an RTX 5070 Laptop GPU, but the venv has torch 2.15.0+cpu
  (`torch.cuda.is_available()` is False), and the VGGT wrapper requires CUDA. Nothing that reconstructs
  windows can run. Also, `fuji_core_v3` is already the current protocol and its west overview was found
  degenerate (see "Joint Fuji v3 rerun" entries above), so a v4 protocol with an a-priori validity gate is
  needed first. The full rerun is hours of GPU time, longer than this session's 25 min timeout.
- **Not done, on purpose:** no protocol bump, no rows, no table edits, no "unreliable" notes removed, G3 not
  re-decided. Nothing fabricated.
- **To unblock:** install a CUDA build of torch for Blackwell (cu128+) into `.venv`, confirm
  `torch.cuda.is_available()`, then run the steps in the "Joint Fuji v3 rerun" proposal (diagnose west
  overview, validity gate, `fuji_core_v4`, `overview --force`, re-tune, rerun, `fuji_report`,
  `npm run sync:results`) as a multi-hour job outside the 25 min task window.

## R5 test-tree run with frozen R3+R4 config: BLOCKED, upstream inputs missing (2026-12-08)

- **Wanted:** test-tree run (v2, sync, Sum/Max/Median from the same detections) for k=3,5,10,20 with the frozen R3+R4 config, paired-MAE CIs, k=10 failure breakdown, G3 per k, "before vs after" table.
- **Why it can't run:** R2, R3 and R4 are marked `[!]` (wip commits only). `configs/fuji_core_tiled.yaml`, `results/detector_sweep_fuji_train.csv` and `results/ghost_sweep_fuji_train.csv` do not exist, so there is no frozen config to evaluate. Freezing it requires training-split sweeps, and running the test trees with an unfrozen config would break the train/test protocol. The R1 rerun (the "before" column) is also still `[!]`.
- **Environment note:** `.venv` torch is now 2.11.0+cu128 and `torch.cuda.is_available()` is True, so R2-R4 and R1 can be retried; the sweeps are multi-hour jobs.
- **Not done, on purpose:** no test-tree run, no CSV rows, no site sync, no G3 decision, no docs table. Nothing fabricated.
- **To unblock:** rerun R1, R2, R3, R4 in order on this GPU, then R5.

## R7 FruitNeRF zero-shot evaluation: BLOCKED, no data and no frozen config (2026-12-09)

- **Wanted:** frozen R5 config with only the text prompt changed per fruit, plus Sum/Max/Median, at k=10 and k=20, with per-scene wall-clock (detector, VGGT, association), a `fruitnerf` block in `results/benchmark_summary.csv`, and `docs/RESULTS_FRUITNERF.md`.
- **Why it can't run:** (1) `data/fruitnerf/` does not exist (26.9 GB Zenodo 10869455 not downloaded; R6 only verified the loader on fixtures). (2) R5 is `[!]`, so there is no frozen config to apply (see the R5 entry). Running an unfrozen config would break the zero-shot protocol.
- **Not done, on purpose:** no rows, no docs, and no "published, not rerun" reference rows either, because their paper table/page citations could not be verified offline in this session. Nothing fabricated.
- **To unblock:** download both Zenodo zips into `data/fruitnerf/`, run `python -m bench.datasets.fruitnerf`, finish R1-R5, then run R7.

## R9 Conditional SAM2 mask lifting: NOT RUN (2026-12-09)

- **Condition:** run only if R5's k=10 breakdown names duplicates as the largest error source.
- **Status:** R5 is `[!]` (blocked, no frozen R3+R4 config; see the R5 entry), so no k=10 breakdown exists and the condition cannot be shown to hold. Not established as the largest error source per R5.
- **Not done, on purpose:** no `lift_region: mask` run, no SAM2 weights fetched, no rows. Nothing fabricated.
- **To unblock:** finish R1-R5; if the R5 breakdown names duplicates first, run R9.

## D1 Real-photo demo gallery without Fuji images: BLOCKED (2026-12-09)

- **License:** R6 confirmed FruitNeRF is CC BY 4.0, so its images may be shown publicly with attribution.
- **Why it can't run:** `data/fruitnerf/` does not exist (26.9 GB Zenodo 10869455 not downloaded), so there are no scenes to export with `scripts/build_demo.py`. The multi-GB download is out of scope for an unattended run. Synthetic exports are also impossible without the data, and no own captures exist.
- **Checked:** `web/public` contains zero Fuji-named files; the only demo is `demo/tiny`.
- **Not done, on purpose:** no `render-posters.mjs` and no new scenes, because nothing could be tested against real output. Nothing fabricated.
- **To unblock:** download the FruitNeRF zips into `data/fruitnerf/`, then export 2-3 scenes (real trees first, one synthetic), label each in `provenance.json`, and add the poster script.

## W1 consistency pass (2026-12-09)
- R1 is `[!]`, so no post-R1 k=10 result exists; the Fuji numbers in README, `docs/RESULTS_FUJI.md`, `docs/GATES.md`, the home "Honest numbers" copy and `web/content/benchmark/benchmark_summary.csv` all match `results/benchmark_summary.csv` (protocol `fuji_core_v2`; k=10 MAE v2 40.1, Max 31.1, Sum 68.2). The home copy ("beats adding up the photos, biggest single photo still does better") agrees. These are the pre-R1 numbers and remain the latest; re-run this pass after R1 lands.

## E1 repo hygiene and CI readiness (2026-12-09)

- **CI check:** `.github/workflows/ci.yml` already runs `ruff check .`, `ruff format --check .` and `pytest -m "not slow and not gpu"` (job `test`, plus `full-cpu`), and a `web` job running `npm ci`, lint, typecheck, `npm test`, `npm run build`, then Playwright e2e. No workflow change needed.
- **Manual step for the owner (not run, `CLAUDE.md` untouched):** `CLAUDE.md` is currently untracked and ignored, so this is only needed if it ever gets staged or committed:

  ```
  git rm --cached CLAUDE.md
  ```

- **Still tracked despite being agent files:** `.claude/hooks/*`, `.claude/settings.json`, `.claude/skills/*`. Untracking them rewrites nothing in history but changes the published tree, so it is left to the owner: `git rm -r --cached .claude`.
- `.gitignore` now also covers `.claude/settings.local.json`, `.hypothesis/`, `node_modules/`, `tmp/`, `scratch/`.

## E3 `make reproduce-fruitnerf` stops at the missing R7 runner (2026-12-09)
- `make reproduce-fuji` and `make reproduce-fruitnerf` exist and are verified only by `make -n` (`tests/test_makefile_repro.py`); no real run was made (needs GPU, raw data, hours).
- `reproduce-fruitnerf` runs the loader check, then exits 2 because `scripts/run_fruitnerf.py` does not exist (R7 is blocked, see the R7 entry). It never fakes a run. Add that script and the target works as written.

## E7: privacy model file needed for real blurring
- Blur is wired and default-on for uploads, but no face/plate model is bundled (cv2 ships none; no downloads allowed). Set `COUNTONCE_PRIVACY_MODEL` to an OpenCV `.xml` cascade or YuNet `.onnx` in the worker environment (Modal: bake into the image), or set `COUNTONCE_PRIVACY_BLUR=0` knowingly. Until then upload jobs fail with "privacy_model_path is not set".

## A3 Single-factor ablation & runtime tables: BLOCKED, upstream CSVs missing (2026-12-09)

- **Wanted:** single-factor ablation (detector x tiling x ghost filter x associator) and a runtime table (CountOnce s/scene on a stated GPU vs published FruitNeRF training time) in `results/` and `docs/REPORT.md`.
- **Why it can't run:** R1, R5 and R7 are `[!]`. `results/ghost_sweep_fuji_train.csv`, any R5 test-tree CSV and any R7/FruitNeRF block do not exist, so the ghost-filter and associator factors and the per-scene wall-clock have no source. Only the partial R3 sweep (`results/detector_sweep_fuji_train.csv`) exists and is already in REPORT's R3 table. `results/profile_variants.csv` holds only `missing input` error rows. The FruitNeRF training-time figure is from memory and unverified.
- **Not done, on purpose:** no ablation or runtime table generated; nothing fabricated.
- **To unblock:** finish R1-R5 and R7, then build the tables from those CSVs.

## R2-R4 code done; GPU sweeps pending, west overview must be rebuilt first (2026-12-09)

- Code and CPU tests are done (see the DEVIATIONS entry of the same date). The sweeps were NOT run in the session.
- **Run:** `setsid nohup scripts/run_cv_gpu_sweeps.sh > runs/cv_sweeps/driver.log 2>&1 &` (resumable, `.partial`
  then rename). It refuses to start while `run_fuji_core.py check-overview` fails. Right now **west fails**, so
  first run `PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py overview --sides west --force` (gated
  registration, cached recon), or run east-only with `CV_SIDES=east` and state that in the results.
- If no registration candidate passes the gate, the rebuilt overview still fails and the west overview needs a
  deeper fix (for example a camera-path prior in ICP). Do not relax the limits after seeing counts.
- After the sweeps: summarize R2 under "Detector" and the R4 k=10 training bias in `docs/RESULTS_FUJI.md`,
  commit `configs/fuji_core_tiled.yaml`, and tick R2-R4.

## P1 audit: "unordered photos" claim instances, flagged for P6 (2026-12-09)

No web page or README says "unordered photos" outright. The instances below make or touch the claim and should be re-checked against the post-fix R2-R5 results in P6.
- `README.md:138` (Photo order bullet): already narrowed to the association step; says end-to-end order invariance does not hold (VGGT is order-sensitive). Keep, but update numbers if reruns change them. Its evidence CSVs were produced with the pre-fix alignment.
- `web/src/app/research/page.tsx:55`: "VGGT is sensitive to photo order, so re-running with shuffled photos can change the count." Consistent with the evidence; confirm after rerun.
- `web/src/app/benchmark/page.tsx:163`: "Ordered against shuffled photos, and results by scene type." Listed as a planned experiment; no end-to-end result backs it. Reword or remove in P6.
- Outside the scope of P1 but carrying the same wording: `docs/REPORT.md:15`, `docs/REPORT.md:29`, `docs/CAPTURE_GUIDE.md:3`, `docs/EXPLAINER.md:292,300`, `docs/archive/PLAN.md:221,225,1405` (PLAN §0.6/DEVIATIONS already narrow it). The public pitch line in PLAN §14 (`PLAN.md:1405`) still says "count objects across unordered photos".

P1 change: `/`, `/research`, `/benchmark` now show a "Pre-fix alignment — rerun in progress" notice linking to the alignment note in `docs/RESULTS_FUJI.md`. The home heading "Honest numbers" became "Numbers so far (pre-fix)". Remove `PreFixNotice` (`web/src/components/benchmark/prefix-notice.tsx`) once post-fix CSVs are synced.

## P7 (Real FruitNeRF demo scenes) — blocked 2026-12-09
`data/fruitnerf/` is empty (not extracted), same root cause as R7. Nothing exported; no Fuji images were added under `web/public`. Unblock: download and extract FruitNeRF (CC BY 4.0, keep attribution) into `data/fruitnerf/`, then rerun P7.

## SC1: FruitNeRF oracle arm not rebuilt (2026-12-10)
`data/fruitnerf` ships no instance masks (only `semantics*/`), no `fruits.obj` and no depth, so true boxes and an occlusion test cannot be built. The oracle panel was not removed: after fixing the 64 px grid it runs on synthetic episodes at 640 px with true geometry and is labelled synthetic. Needs a full FruitNeRF extract (fruits.obj) to do the real-geometry version.

## SC3: blocked, SC2 produced no diagnosis (2026-12-10)
SC3 may only change the algorithm if justified by SC2's diagnosis. SC2 ended with `error_max_turns` (40 turns) and was marked `[!]`: `docs/K20_DIAGNOSIS.md` does not exist, and `results/k20_diagnosis/runs.csv` has 44 rows covering only the `apple` scene (not all synthetic trees, no k=20 conclusion drawn, no figure). The cause (geometry vs association vs resolution/chunking) is therefore unnamed. Picking a fix now would be guessing and would break SC7's rule that algorithm changes need SC2's justification.
- **Not done:** `configs/pivot_a_v2fix.yaml`, the k=20 vs k=10 regression test, the DEVIATIONS entry. No code changed.
- **To unblock:** re-run SC2 with a larger turn budget (`bench/k20_diagnosis.py`, `bench/k20_report.py` and `bench/k20_truth.py` are committed; run `.venv/bin/python -m bench.k20_diagnosis --out results/k20_diagnosis` over all synthetic trees, then write the doc and figure), tick SC2, then rerun SC3.

## SC4: blocked, SC3 protocol and fixed v2 do not exist (2026-12-10)
SC4 reruns Pivot A under SC3's leave-one-scene-out protocol with the fixed v2. `configs/pivot_a_v2fix.yaml` is missing, SC3 is `[!]`, and SC2 produced no `docs/K20_DIAGNOSIS.md`. Running now would only reproduce the old v2 under a new tag, and the before/after table would be meaningless. No code, CSV, figure or site/README change was made.
- **To unblock:** rerun SC2 (see the SC3 entry), then SC3, then SC4.

## SC4: still blocked, SC3 not finished (2026-12-11)
SC2 is now done (`docs/K20_DIAGNOSIS.md` exists). SC3 is still `[!]`: `configs/pivot_a_v2fix.yaml` does not exist, there are no per-fold settings, and the k=20 regression test is missing. The only SC3 work so far is a WIP commit (`bench/sc3_explore.py`, a `v2_gate` option). SC4 would have no fixed v2 or LOSO protocol to run, so the before/after table would be meaningless. No CSV, figure, site or README change was made.
- **To unblock:** finish SC3 (depth fix first, then the visibility test, per SC2), then rerun SC4.

## SC3: LOSO grid run too long for one session (2026-12-11)
Fix levers found and implemented (`lift_conf_percentile` use, `v2_gate`, `v2_depth_tol`, `bench/sc3_loso.py`, `configs/pivot_a_v2fix.yaml` grid, `tests/test_k20_regression.py`), but the 504-run LOSO grid (7 cells x 9 scenes x k{3,5,10,20} x 2 samples) did not finish inside the 90-minute session cap (real-scene rows take 80-170 s). Left running detached; it is resumable.
- **To finish:** check `wc -l results/sc3/loso_grid.csv` (expect 505 lines) and that no `bench.sc3_loso run` is alive; if short, rerun `.venv/bin/python -m bench.sc3_loso run` (resumes). Then `.venv/bin/python -m bench.sc3_loso select`, run `pytest tests/test_k20_regression.py`, fill the DEVIATIONS SC3 entry from `results/sc3/loso_folds.csv`, tick SC3. If apple's fold fails the test, say so in DEVIATIONS rather than loosening TOL.

## A2b: blocked, A2 produced no committed v4 results (2026-12-11)
A2b updates the paper and one-pager with the v2 vs v4 comparison, and every number must cite a committed CSV. A2 is still `[!]`: `results/v4/` (LOSO grid, smoke CSV) is untracked and incomplete, there is no v4 `finding.json`, `per_tree.csv` or `per_seed.csv`, and G-A part 1 is not recorded. Writing v4 numbers now would mean quoting uncommitted or untuned smoke runs. No paper or one-pager edit was made.
- **To unblock:** finish A2 (`python -m bench.v4_loso run` then `select`, then the Pivot A v4 rerun and `bench.pivot_a_v4_report`), commit the CSVs, then rerun A2b.

## 2026-12-11: Twenty-first tech-lead audit — open (owner: Shreev)
- **State found:** `ruff check .` green; filtered pytest 1328 passed, 26 skipped, 1 xpass (`test_agent_rules_file_untracked`, `CLAUDE.md` is no longer tracked); `ruff format --check .` fails on 6 files (CI runs it). Queued as C2.
- **A2 is no longer blocked by the grid:** `results/v4/loso_grid.csv` holds all 648 rows (9 cells x 9 scenes x 4 k x 2 samples) and no run is alive, but `bench.v4_loso select` was never run (`configs/v4.yaml` `folds: null`) and the grid CSV is git-ignored. Queued as C1 (select, then the GPU rerun). A2b follows as C3.
- **SC3 grid abandoned at 26/504 rows** (superseded by A1/v4), which leaves `tests/test_k20_regression.py` permanently skipped. Queued as C2.
- **Queued (C1-C8, `TASKS_OVERNIGHT.md`):** A2 unblock, CI hygiene, A2b, A4 static-scene check, A6 per-object uncertainty, A3 exemplar path, A9 collection estimator, A10 SparseCount-Synth first slice.
- **Owner actions (not queued; agents cannot do these):**
  - Capture day (H1) for G-C: >=25 own scenes across >=4 domains, >=3 zero-target. Blocks A8 calibrated ranges on real data, A13, G-C.
  - Interviews (H3) and the professor meeting (H4); `docs/INTERVIEWS.md` has the template.
  - Modal credentials and a spend cap for B1/B3 (L4 worker); without them the Modal steps stay `[!]`.
  - Full FruitNeRF extract with `fruits.obj` (SC1) if the real-geometry oracle panel is wanted.
  - Privacy model file for upload blurring (E7, `COUNTONCE_PRIVACY_MODEL`).
  - Free-tier VLM API key(s) for A12, stored in the environment only.
  - Optional: `git rm -r --cached .claude` (E1), and whether to keep `docs/design-refs/qa-2026-12-12/` if C2 finds it is not B16 output.

## A2 / C1: v4 folds selected, Pivot A v4 run in flight (2026-12-11)
- Folds committed: `bench.v4_loso select` wrote `configs/v4.yaml` `folds:` and `results/v4/loso_folds.csv`; per-fold cells recorded in the DEVIATIONS A1 entry. `.gitignore` now whitelists the v4 grid/folds and the `results/pivot_a_v4/` outputs.
- The GPU run (`python -m bench.pivot_a_v4 run`, 144 v4 rows expected, about 1 row/min, slower at k=20) was still running at session end: 29 of 144 rows done, in detached tmux session `v4run`, log `logs/pivot_a_v4_run.log`. G-A part 1 is NOT decided; A2 stays `[ ]`, and C3 (A2b) stays blocked.
- **Resume** (safe, the run skips finished rows; check `tmux ls` and `nvidia-smi` first):
  1. Only if `v4run` is gone and `wc -l results/pivot_a_v4/v4_runs.csv` is below 145: `cd ~/countonce && tmux new-session -d -s v4run ".venv/bin/python -m bench.pivot_a_v4 run >> logs/pivot_a_v4_run.log 2>&1"`
  2. `.venv/bin/python -m bench.pivot_a_v4 merge && .venv/bin/python -m bench.pivot_a_v4_report`
  3. Commit `results/pivot_a_v4/{sweep.csv,v4_runs.csv,per_tree.csv,per_seed.csv,finding.json,*.png}`, then finish A2's DONE WHEN (apple correct-merge counts per k, s/tree + peak VRAM, G-A part 1 here, REPORT/README/ONE_PAGER from the CSVs) and flip A2 to `[x]` in `TASKS_LANE_A.md`.

## C2 (2026-12-11): B16 leftovers left for the owner (resolved by D1)
- `docs/design-refs/qa-2026-12-12/` (untracked, 9 pages x 2 viewports, all axe/console/overflow clean, no README or Lighthouse files) is a later re-run of the `visual-qa` spec than the committed `qa-2026-12-11/`. D1 update: it is now tracked (swept in by `0fb3bfc`) and has a README marking it as the newer B16 re-run (no Lighthouse). Owner: keep it or `git rm -r` it.
- `docs/design-refs/UI4-photo-mode-390x844.png` was modified by `web/e2e/photo-mode.spec.ts` (a different spec), not the visual-qa run; restored with `git restore`.
- Finding: the v4 apple k=20 regression test fails (MAPE 1.443 vs 0.302 at k=10); recorded in DEVIATIONS C2 and kept as a strict xfail.

## 2026-12-11: C8 full SparseCount render still running (not a blocker; in flight)
- `python -m synth.sparsecount render --subset all --out data/sparsecount_full` (504 scenes, detached, resumable; log `logs/sparsecount_full.log`, stats `logs/sparsecount_full_stats.csv` written at the end). Re-run the same command to resume (a scene file that exists is not rewritten). Pilot (84 scenes) is done and committed as stats only.

## 2026-12-11: Twenty-second tech-lead audit — open (owner: Shreev)
- **State found:** `ruff check .` and `ruff format --check .` green. Filtered pytest (`-m "not slow and not gpu"`): 1402 passed, 25 skipped, 3 xfailed, 1 error. The error is the `tests/conftest.py` results guard catching the live `v4run` writing `results/pivot_a_v4/runs/*`; no test is at fault. Queued as D1 (5): skip subtrees with a live `.running` marker.
- **In flight (not blockers):** `v4run` (Pivot A v4) at 64/144 rows; `synth.sparsecount render` at 271/504 scenes. A2 and A2b are queued as D2. D2 does nothing while the run is alive.
- **Found:** `scripts/overnight_orchestrator.sh` uses `git add -A` for `wip:` commits. That swept `docs/design-refs/qa-2026-12-12/` into `0fb3bfc` (the C2 entry above said that folder was left for you), and the untracked `./jobs.db` will be swept next. Queued as D1. There's no `CLAUDE.md` in this checkout (it is git-ignored since M21); the rules come from `docs/MASTER_PROMPT.md`.
- **Lane files out of sync:** `TASKS_LANE_A.md`/`TASKS_LANE_B.md` still show A1, A10, B8-B16 unticked, but the work is done. Queued as D1 (6).
- **Queued (D1-D8, `TASKS_OVERNIGHT.md`):** hygiene, finish A2/A2b, A3 per-domain P/R, A11 SparseCount package, A5 incremental engine, A7 NBV in simulation, A8 calibrated ranges on available data, A16 reproduce targets. Lane B product work (B2 MCP, B5 collections, B12, B14, B15) comes in the next audit.
- **Owner actions (agents can't do these; not queued):**
  - Decide on `docs/design-refs/qa-2026-12-12/`. It is committed now (by accident). Keep it as the newer B16 evidence, or `git rm -r` it.
  - Decide on the untracked `./jobs.db` at the repo root (Dec 11 19:32). D1 adds `*.db` to `.gitignore` and does not touch the file.
  - Still open from the 21st audit: capture day H1 (G-C, A8 real part, A13), interviews H3 and the professor meeting H4, Modal credentials and a spend cap (B1/B3, A5 L4 latency), the full FruitNeRF extract with `fruits.obj` (SC1), the privacy model file (E7), and free-tier VLM API keys (A12).

## D1 (2026-12-11): repo hygiene done; `./jobs.db` left for the owner (done)
- The orchestrator's `wip:` commit now uses `git add -u` (the script is an untracked agent file; `tests/test_repo_hygiene.py` greps it for `add -A` / `add .`). `*.db` is in `.gitignore`.
- `./jobs.db` (Dec 11 19:32) most likely came from a manual `countonce jobs`/`serve` run: the CLI default is `--db jobs.db` relative to the cwd. Tests and `e2e_api_server.py` use temp dirs. I kept that user-facing default and did not touch the file. Owner: delete it or keep it.
- Detached runs (`bench.pivot_a_v4 run`, `synth.sparsecount render`) write `.running` (`{pid}`) in their output dir; the `tests/conftest.py` guard ignores subtrees whose marker names a live pid. The runs already in flight have no marker, so the guard still trips until they restart.
- A3 in `TASKS_LANE_A.md` stays unticked until D3 lands.

- **2026-12-11 (D2): still running, 93/144 rows (v4_runs.csv 94 lines incl. header), `v4run` alive.** A2 and A2b unchanged; D2 re-queue once the run completes.

## G-A part 1: NOT met (A2 finished, 2026-12-11)
Pivot A v4 (LOSO folds, 144 v4 rows, 0 errors) is complete and committed (`results/pivot_a_v4/`). Gate G-A part 1 needs (i) v4 error at k=20 <= k=10 and (ii) v4 beats Sum and Max at k>=5 on most scenes with scene-bootstrap CIs. Result:
- (i) **Fails.** v4 MAPE is 47.5% at k=10 and 72.9% at k=20. Only 5 of 9 scenes have k=20 <= k=10 (lemon, peach, pear, plum, and mango, which is detector-limited at about 100% either way); the apple, real tree 01, 02 and 03 get worse. Apple k=20 is still over-counted (MAPE 142% vs 29% at k=10), as in DEVIATIONS C2.
- (ii) **Fails.** v4 beats Max at k=3, 5, 10 (9, 9, 8 of 9 scenes; k=5 advantage +20.9 points, CI [+10.8, +31.6]) but not at k=20 (7 of 9 scenes, mean -0.6 points, CI [-49.6, +39.4]). v4 does **not** beat Sum at k=5 (2 of 9 scenes, -4.1 points, CI [-13.1, +6.2]); it beats Sum at k=10 only in 4 of 9 scenes (+20.2, CI [-8.1, +52.6]) and at k=20 in 7 of 9 (+119.7, CI [+61.5, +180.6]).
- Improvement over v2 is real at k=10 (62.1% to 47.5%) and k=20 (174.3% to 72.9%), but v4 is worse than v2 at k=3 (65.1% vs 56.3%, 0 of 9 scenes better, p=0.004). Cost: 125.5 s per tree at k=20 vs 77.6 s for v2; peak VRAM unchanged (6.0 GB at k=20). Details `results/pivot_a_v4/{before_after,cost}.csv`.
- **Decision:** G-A part 1 is not met, so G-A part 2 (SparseCount-Synth test) is moot, and NBV research, paper v2 and "works" claims stay locked. The site and README keep the descriptive wording. Owner may override. Apple correct merges per k (SC2 truth, `results/pivot_a_v4/apple_merges.csv`): see REPORT "Pivot A v4".

## A5 incremental engine (D5, 2026-12-11)
- Status: code + CPU tests done (`countonce/incremental.py`, `tests/test_incremental.py`, `countonce count --incremental`). RTX 5070 latency committed in `results/incremental_latency.csv` (tree_01, 12 photos, VGGT + GDINO, v4; recon dominates and grows ~0.5-0.9 s per added photo, 3.3 s at 5 photos to 8.9 s at 12).
- **Pending:** the L4 column. Needs Modal credentials; run `python -m bench.incremental_latency --device l4` on the worker and append (same CSV, `device` column).
- Not a count-accuracy result: the real-tree counts in the CSV (57 -> 264) grow as photos are added and were not scored against GT; accuracy evidence is the synthetic known-camera tests only.

**Update 2026-12-11 (D8):** `make reproduce-fruitnerf` now rebuilds the nine-tree results via Pivot A (CPU) instead of stopping at R7; see DEVIATIONS A16. The raw-image runner remains R7-blocked.

## B1 Count API: real Modal run on a FruitNeRF tree (2026-12-11) [!] blocked on credentials
- Done and tested without Modal: `/v1` API (`countonce/api/v1.py`, `contracts/openapi.yaml`), fake-worker e2e (`tests/test_api_v1.py`), and the Modal queue runner (`countonce/jobs/modal_runner.py`, `countonce worker --runner modal`, tested with a stubbed POST).
- **Blocked:** `modal` is not installed and `~/.modal.toml` does not exist, so nothing was deployed and no real L4 run was made. No `/v1` result below is from real photos.
- **To unblock (owner):** `modal setup && modal deploy deploy/modal_worker.py` (set `WORKER_TOKEN` in the `countonce-worker-token` secret). Then, on the API host: `COUNTONCE_MODAL_URL=<printed url> COUNTONCE_MODAL_TOKEN=<token> countonce worker --db jobs.db --runner modal` next to `countonce serve-api`, mint a key (`countonce jobs` / `create_api_key`), and `POST /v1/jobs` with 8-12 photos of one FruitNeRF tree (`photos_b64`). Record count vs ground truth here.
- **Set the spend rates from the measurement:** `COUNTONCE_V1_USD_PER_JOB` / `COUNTONCE_V1_USD_PER_PHOTO` default to 0.02 / 0.01 USD (an estimate, not an invoice), daily cap 5 USD per key (`COUNTONCE_V1_DAILY_SPEND_CAP_USD`, `..._GLOBAL_DAILY_SPEND_CAP_USD`). Replace with the L4 cost per tree once a run exists. Also: the same Modal credentials unblock the A5 L4 latency column.
- Not yet deployed anywhere: "`api/` deployed" in the B1 text means the code is deployable (`deploy/` + `serve-api`); no hosted instance exists.

## B2 (2026-12-12): MCP server built; live VLM-vs-tool run and screen recording pending
- Done: `countonce/mcp_tool.py` (`count_objects`, API-client, typed errors), `countonce-mcp` script, `mcp/` launcher + Claude Desktop config example, `docs/MCP.md`, tests `tests/test_mcp_tool.py`, real stdio transcript `docs/assets/mcp_demo_transcript.json` (fake worker; protocol demo only).
- **Blocked on you:** (1) the VLM-vs-tool comparison needs a VLM/Claude API key and real counts from a deployed Modal worker (same blocker as B1); protocol is in `docs/MCP.md`, no numbers are claimed. (2) Recording the live Claude Desktop session (screen capture) cannot be done headless. (3) Sandbox `.venv` now has `mcp==1.30.0`, so the MCP tests run instead of skipping.

## B3 Ops: real deploys (2026-12-12) [!] blocked on credentials
- `/status`, the alerts, `python -m countonce.ops` and `docs/DEPLOY.md` are done and tested locally. Nothing was deployed: no `VERCEL_TOKEN` and no Modal credentials.
- **Blocked on you:** (1) `modal deploy deploy/modal_worker.py`, then set `COUNTONCE_MODAL_URL` for the runner; (2) deploy the API and site projects and set `COUNTONCE_PUBLIC_URL`, `COUNTONCE_V1_GLOBAL_DAILY_SPEND_CAP_USD`; (3) measure one real job to replace the placeholder spend rates; (4) wire an alert transport (the repo only exposes `alerts` and an exit code).

## A13 (2026-12-12): own-capture ingest ready, waiting on capture data [!]
- Done: `scripts/ingest_captures.py` now records `domain` (7 showcase domains, validated; scene-list template carries them) next to `zero_target`; `scripts/capture_splits.py` freezes splits by physical scene (`freeze`/`verify`) and reports the G-C measurement part (`gate`: scene/domain/zero-target thresholds, test-split MAPE, within-10%, zero-target false count, range coverage, owner error target). Tests: `tests/test_ingest_captures.py`, `tests/test_capture_splits.py`. Procedure in `docs/CAPTURE_GUIDE.md`.
- **Blocked on you (H1):** capture day (>= 25 scenes, >= 4 domains, >= 3 zero-target), hand counts, and the owner's error target from interviews (H3). Then: ingest each scene, `capture_splits.py freeze`, run all methods on the registry, `capture_splits.py gate`. No numbers are claimed before then.

## A14 (2026-12-12): Fuji appendix, R1 stopped at the per-window rotation gate; R5 not run [!]
- **West-overview gate now passes.** `run_fuji_core.py overview --sides west --force` (28 s, GPU) picked registration candidate 5: scale 3.85, 447 instances, 0.045 m median error, camera monotonic fraction 0.80, no gate problems. `check-overview`: east ok, west ok. (Previous: span 0.87 m vs 10.4 m, monotonic 0.54.) Protocol is `fuji_core_v4`, `fuji_core_v3` is in `STALE_PROTOCOLS`.
- **R1 grid stopped after 2 of 12 configs (score 0.2, merge_k 0.3 and 0.5; training trees Tree09-11; k=5 and 10; v1+v2).** Per-window alignment (a-priori gate `MAX_ROT_ERR_DEG` = 10 deg, median camera rotation error) fails on 6 of the 12 training windows, identically in both configs (alignment does not depend on score/merge_k, so the other 10 configs would fail the same windows):

  | Window | Median camera rotation error | Result |
  |---|---|---|
  | Tree09 east k=5 | 14.9 deg | FAILED |
  | Tree10 east k=5 | 14.6 deg | FAILED |
  | Tree10 west k=5 | 13.2 deg | FAILED |
  | Tree10 west k=10 | 12.7 deg | FAILED |
  | Tree11 west k=5 | 13.9 deg | FAILED |
  | Tree11 west k=10 | 13.5 deg | FAILED |

  The other 6 windows pass (e.g. Tree11 east k=10: scale 1.52, cam rms 0.083 m, span 0.43 m).
- **Consequence:** the `configs/fuji_core.yaml` freeze rule needs all 12 window rows complete, so no config qualifies and it was not changed. R5 (test trees, read once) was not run and no test number was produced; R2-R4 were not run either. Fuji stays an appendix; `docs/REPORT.md` R1/R5 stay TODO. Partial CSVs: `results/fuji_tune4_s0.2_k0.{3,5}.csv`; logs under `runs/fuji_core/tune4_*.log`.
- **To unblock (Shreev's decision):** the rotation gate is a-priori, so loosening it to pass these windows would be tuning against the gate and was not done. Options: drop k=5 for Fuji (short camera path, poorly constrained rotation), or fix the GT camera-orientation convention in the overview.

## 2026-12-12: Z-MORNING gate status and owner checklist — open (owner: Shreev)
- **G-A part 1: NOT met** (v4 k=20 MAPE 72.9% vs 47.5% at k=10; fails beat-Sum at k=5). **G-A part 2: moot.** **G-B: NOT measured** (needs a deployed worker and your stranger test, <3 min phone-to-count, <3 s result load). **G-C: NOT measured** (zero own captures; needs >=25 scenes, >=4 domains, >=3 zero-target, your error target, >=2 real users).
- **Open `[!]` blockers:** B1 (no Modal credentials), B2 (VLM key, deployed worker, desktop recording), B3 (no `VERCEL_TOKEN`/Modal), A13 (capture day), A14 (R1 rotation gate; R5 not run). Each has its own section above.
- **Owner order:** (1) capture day H1; (2) G-A and Fuji decisions; (3) Modal setup and spend cap; (4) G-B stranger test; (5) interviews H3 / professor H4; (6) pre-push history decision and secret scan, then push and deploy; (7) VLM keys, privacy model file, FruitNeRF extract, `docs/design-refs/qa-2026-12-12/` and `jobs.db` keep-or-delete. Full list in `docs/MORNING_SUMMARY.md`.

## 2026-12-12: Twenty-third tech-lead audit — open (owner: Shreev)
- **State found:** `ruff check .` and `ruff format --check .` green. Filtered pytest (`-m "not slow and not gpu"`): 1503 passed, 25 skipped, 3 xfailed, **1 failed** (`tests/test_mypy_clean.py`, `bench/vlm/client.py:151`). The CI `mypy` step (`.github/workflows/ci.yml:76`) reports 69 errors in 18 files, so hosted CI would be red. All MASTER_PROMPT A/B tasks are done or `[!]`.
- **Gaps found:** (1) SparseCount leaderboard scores only 9 of 79 test scenes (FruitNeRF only), although the full 504-scene render finished. (2) A12 VLM predictions are committed but not on the leaderboard. (3) A5 incremental count on tree_01 grows 57 to 264 over 12 photos and was never checked against the batch count. (4) Pre-existing e2e failures (`info-pages` how-it-works, `pivot-research` home poster) were never fixed, and the full e2e suite has not been run overnight. (5) G-A part 1 failed and its cause at k=20 is not diagnosed. (6) Lane files stale again (A5, A8, A12, A14, A15, B1-B7, B12, B14, B15 unticked).
- **Queued (E1-E7 + Z-MORNING-2, local `TASKS_OVERNIGHT.md`):** mypy/CI + lane sync, web e2e fixes, VLM leaderboard row, all methods on SparseCount-Synth test, incremental-vs-batch check, v4 k=20 diagnosis + pre-registered v5 flag, v3 matcher retrain on SparseCount-Synth (Strong tier, Track C).
- **Note:** `TASKS_OVERNIGHT.md` stays untracked on purpose (PLAN §0.1 rule 6 / M21; `tests/test_repo_hygiene.py` enforces it), so this audit commits only this file. The queue lives in the local copy the orchestrator reads.
- **Owner actions (agents can't do these; not queued):**
  - Capture day H1 (>=25 scenes, >=4 domains, >=3 zero-target, hand counts). Blocks G-C, A13 scoring, the real-data part of A8 and the real-data half of G4.
  - Interviews H3 (sets the G-C error target) and the professor meeting H4.
  - Modal credentials + spend cap (B1/B3 real runs, A5 L4 latency column); `VERCEL_TOKEN` and deploys; G-B stranger test on a phone.
  - Fuji decision from A14: drop k=5 for Fuji or fix the GT camera-orientation convention (the rotation gate is not loosened by agents).
  - Override or accept G-A part 1 "not met"; E6 only diagnoses and pre-registers a fix.
  - Pre-push history decision and secret scan (`gitleaks` not installed), VLM/Claude key for the B2 live comparison, privacy model file (E7 blurring), full FruitNeRF extract with `fruits.obj` (SC1), and keep-or-delete for `docs/design-refs/qa-2026-12-12/` and `./jobs.db`.
  - Gated downloads (VGGT-Omega weights, CountGD++) for Phase 6 Track E/D. Not queued.

## E5 incremental vs batch on real trees (2026-12-12) — BLOCKED on the GPU, harness ready
- **Not run.** The GPU is held by the E4 job (`tmux e4run`, 97% util), the one-GPU-job rule applies, and nothing for this comparison is cached (probed: 0/12 VGGT prefix reconstructions and 0/25 detections per tree for tree_01-03 under the default gdino/vggt config). VGGT is CUDA-only, so there is no CPU path. No numbers are claimed; `results/incremental_vs_batch.csv` does not exist yet and the root cause is **not** established.
- **Harness:** `python -m bench.incremental_vs_batch []` (exits 3 if the GPU is busy; `--wait` polls but could overlap E4 in a lull, so run it only after `tmux ls` shows no e4run). Same 12 picks per tree as `bench/incremental_latency.py`; batch count at step k = v4 over the k-photo recon (same recon cache key as the incremental step, so no extra VGGT call); incremental = `IncrementalState.count`. Columns: incremental, batch, diff, stale, aliases, ids issued, both minus GT (179/113/291, whole-tree GT). Records detections + cameras per step to `results/incremental_vs_batch_rec/<tree>.npz` for the CPU regression test. Resumable per tree (`.partial`, atomic rename).
- **Hypotheses to check first (from reading `countonce/incremental.py`, unverified):** (1) nothing is ever removed, so spurious single-view instances from early noisy reconstructions stay counted (stale objects remain active); (2) with one common camera (step 2) the scale is unobservable (`s = 1`) while VGGT rescales per call, so step-2 objects can miss the 1.5x-size match radius and become duplicates that later aliasing (radius 1.0) does not catch; (3) at hundreds of objects an object split in one step and merged in a later one is aliased only if the survivor was matched in that same step. The existing stub tests use 8-12 objects and perfect lifts, so they cannot show any of these.
- **To finish:** run the harness when the GPU is free, compare `diff` per step, fix the cause, add the replay regression test, tick E5.

## E6: v4 k=20 diagnosed; v5 rerun queued (not run)
- Diagnosis: `docs/V4_K20_DIAGNOSIS.md`, `results/v4_k20_diagnosis/{decomposition_apple,mechanism_all_scenes}.csv`. Dominant duplicate source on apple at k=20: fragmented multi-view tracks (630.5 of 698.3 duplicates, 90%), with 75% of union attempts refused by the reprojection check. Single-view fallback is 10% of duplicates. Truth is apple-only; the causal link to the max-error rule is untested until the rerun.
- Pre-registered candidate: `configs/pivot_a_v5.yaml` (`v4_trim_frac: 0.25`, flag default 0 = v4), LOSO protocol identical to v4, decision rule P1-P3 in the file. Written and committed before any v5 run.
- **F4 (2026-12-12): rerun is now runnable, CPU code only, nothing run.** `bench.v4_loso` and `bench.pivot_a_v4` take `--config` and `--out`; defaults are the v4 paths (`make reproduce-pivot-a` byte-identical). `select` writes `folds:` only into the named config. `v4_trim_frac` reaches the associator (tests in `tests/test_triangulate_v4.py`: flag 0 == v4, 0.25 merges a crafted outlier track; `tests/test_v5_cli.py`). `.gitignore` whitelists `results/v5/{loso_grid,loso_folds}.csv` and `results/pivot_a_v5/{sweep,v5_runs,per_tree,per_seed}.csv|finding.json|*.png`. The v5 runs CSV keeps method name `co_v4_vggt` (assoc is v4 + trim); the dir name tells them apart.
- **Exact rerun commands (GPU, F6; after E4/E5 free the GPU; do not use `uv run`):**
  1. `.venv/bin/python -m bench.v4_loso run --config configs/pivot_a_v5.yaml --out results/v5`  (resumable)
  2. `.venv/bin/python -m bench.v4_loso select --config configs/pivot_a_v5.yaml --out results/v5`  (fills `folds:` in `configs/pivot_a_v5.yaml` only; `configs/v4.yaml` untouched)
  3. `.venv/bin/python -m bench.pivot_a_v4 run --config configs/pivot_a_v5.yaml --out results/pivot_a_v5`  (resumable)
  4. `.venv/bin/python -m bench.pivot_a_v4 merge --config configs/pivot_a_v5.yaml --out results/pivot_a_v5`  (old five methods + v5 rows -> `sweep.csv`)
  5. `.venv/bin/python -m bench.pivot_a_v4_report --sweep results/pivot_a_v5/sweep.csv --out-dir results/pivot_a_v5 --fig docs/assets/pivot_a_v5_where_3d_beats_max.png`
  6. P1-P3 (only these): P1 apple k=20 MAPE <= apple k=10 + 0.10 (per-scene means in `results/pivot_a_v5/per_tree.csv`); P2 9-scene mean MAPE at k=20 <= 72.9 - 10 = 62.9% for `co_v4_vggt` in `results/pivot_a_v5/before_after.csv` (v4 column from `results/pivot_a_v4/before_after.csv`); P3 mean MAPE at k=3, 5, 10 <= 65.1+3, 57.6+3, 47.5+3. Success = P1 and P2 and P3, else record a negative result. G-A part 1 additionally needs v5 to beat Sum and Max at k>=5 with bootstrap CIs (`finding.json`).
  7. Commit the whitelisted files, `git add -f` not needed.

## 2026-12-12: G4 synthetic part (E7), CountOnce-Match v3 on SparseCount-Synth val
- v3 (3 seeds) beats v2 and v4 on identical val inputs: assoc F1 0.967 vs 0.58 / 0.60, count error 4.6 vs 41.5 / 22.7 (CIs in docs/REPORT.md, non-overlapping). Trained and scored on the same synthetic generator with clean detections, so this is in-distribution only. **The real-data part of G4 waits on H1 and is not decided here; the earlier Fuji recommendation (not met) is unchanged.** Test split untouched. Checkpoint v002 registered, not promoted. Training ran on CPU because E4 held the GPU.

## 2026-12-12: Z-MORNING-2 refresh (E1-E7) — open (owner: Shreev for G-B/G-C; next session for E4/E5/v5)
- **G-A part 1: NOT met** (v4 MAPE 47.5% k=10, 72.9% k=20). E6 diagnosed, v5 pre-registered, **not run**. **G-A part 2: moot, and unscored** (E4 not finished). **G-B: not measured** (no hosted instance). **G-C: not measured** (no own captures). G4 synthetic part: v3 beats v2/v4 on Synth val (in-distribution); real part waits on H1.
- **E4 `[!]` in progress:** `tmux e4run` still running at 08:10 (`results/sparsecount_synth/runs.csv.partial`, 1518 run files). Not done: no submission covers 79/79 test scenes, no REPORT table, no G-A part 2 note. Next: wait for it to finish, write submissions through `bench.sparsecount`, commit with per-domain MAPE and bootstrap CIs.
- **E5 `[!]` blocked on the GPU** (section above); run after E4. Root cause of any incremental/batch gap not established.
- **v5 rerun queued** after E4 and E5 (needs a `--config/--out` option on `bench.v4_loso`).
- **Env hazard:** `.venv` has numpy 1.26.4 after an earlier `uv run` (pyarrow ImportErrors; 3 test files uncollectable, 8 failures at E7). Restore numpy 2 when the GPU job is idle; do not use `uv run`.


## 2026-12-12: Twenty-fourth tech-lead audit — open (owner: Shreev)
- **State found:** `ruff check .` is green. `ruff format --check .` is **red** (`countonce/merge/triangulate.py`, left by E6). The filtered pytest run **aborts at collection**: `tests/test_data_stack.py`, `test_etl.py` and `test_synth_dag.py` hit `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`. With those three ignored: 1477 passed, 25 skipped, 3 xfailed, 7 failed, 1 error. The failures are 5 pyarrow ImportErrors, `test_mypy_clean`, and `test_uncertainty::test_coverage_invariant_to_scale_and_shift` (0.2917 vs 0.25, a bin edge). The error is the results guard tripping on E4's writes to `results/cache/recon/`. Bare `mypy`: 442 errors in 84 files (0 after E1). Hosted CI would be red.
- **Root cause of the env break:** `uv.lock` pins `numpy 1.26.4` together with `pyarrow 26.0.1`, which needs NumPy 2. The `uv run` calls in E5 (~07:00) synced `.venv` to that lock: numpy was downgraded, and `pandas`, `pyrender` and `sam2` were removed. The running E4 process loaded its modules before the sync and is still progressing (33/70 scenes). Queued as F1. The `.venv` re-sync waits until no job is using it.
- **Found:** 11 tracked files (8 docs, a design-refs README and 3 generators) contain Obsidian wikilinks (double-bracket links to HANDOFF and DECISIONS) pointing at a private notes vault. These are dangling links in a public repo. Queued as F2.
- **Queued (F1-F7, local `TASKS_OVERNIGHT.md`, untracked on purpose per PLAN §0.1 rule 6):** env/CI repair, wikilink cleanup, finishing E4 once `e4run` ends, `--config/--out` for the v5 rerun (CPU), the E5 run (GPU), the v5 run with P1-P3 (GPU), and frozen v3 on real FruitNeRF trees plus the SparseCount test (G4 evidence, not the decision). The GPU tasks run one at a time in the order F3 → F5 → F6 → F7.
- **Not queued (PLAN items that need you or gated access):** CountGD/CountGD++ and VGGT-Omega/VGG-T3 adapters (gated weights), Kubric/10k-scene scale-up beyond SparseCount (no PLAN gap blocks the current gates), OneScene-Bench (images not published), RGBD-VideoCount/VideoCount (downloads not checked), pilot, and demo video.
- **Owner actions (agents can't do these; not queued):** all items from the 23rd audit remain open: capture day H1, interviews H3, professor meeting H4, Modal credentials and spend cap, `VERCEL_TOKEN` and deploys, the G-B stranger test, the Fuji A14 decision, accepting or overriding G-A part 1, the pre-push history decision and secret scan, the VLM/Claude key for B2, the privacy model file, the FruitNeRF `fruits.obj` extract, keep-or-delete for `docs/design-refs/qa-2026-12-12/` and `./jobs.db`, and gated downloads (VGGT-Omega, CountGD++). New: if you prefer not to let an agent re-sync `.venv`, run the sync command F1 writes here yourself once `e4run` finishes.

## F1: env repair (2026-12-12)
- `pyproject.toml` now has `[tool.uv] override-dependencies = ["numpy>=2"]` (vggt's pinned commit declares `numpy<2` but runs on NumPy 2; pyarrow 26 needs NumPy 2). `uv.lock` re-locked: numpy 2.4.6/2.5.5, no numpy/pyarrow conflict. The lock had also drifted on `mcp` (2.3.0, pyproject says `<2`), now 1.30.0.
- Validated in a scratch venv (`UV_PROJECT_ENVIRONMENT=/tmp/f1venv uv sync --frozen` with all extras incl. `worker`): filtered pytest 1519 pass / 0 fail / 0 error, `mypy` and `mypy countonce` 0 errors, ruff check and format clean.
- **`.venv` NOT re-synced: `tmux e4run` (bench.sparsecount_synth) is alive.** Once it is gone run, from the repo root, without `uv run`:
  `UV_NO_SYNC=0 UV_PROJECT_ENVIRONMENT=.venv uv sync --frozen --extra dev --extra test --extra data --extra recon --extra hf --extra worker`
  then `.venv/bin/pytest tests/test_env_consistency.py`. Note the lock resolves torch 2.15 / opencv-python (worker), newer than the 2.11 in `.venv`; if the GPU stack must stay at 2.11, instead run `uv pip install --python .venv/bin/python "numpy>=2" pandas` style targeted fixes (`pycolmap` is also missing from `.venv` now).
- No committed code imports pandas, pyrender or sam2, so no extras were added for them.
- 2026-12-12 (F3): E4 still running, 38/70 scenes (tmux e4run alive, pid 1000888). Nothing changed; no submissions or scores written. Re-run F3 after it exits.

## 2026-12-12: F5 (E5 incremental vs batch) not run — GPU busy
- `tmux ls` shows `e4run` alive and `nvidia-smi` reports 92% GPU utilisation, so per the F5 rule nothing was launched. E5 stays `[!]`; no numbers, no hypotheses checked. Re-queue once `e4run` exits (command in the E5 entry above).

## 2026-12-12: F6 (v5 run, P1-P3) not run — GPU busy
- `tmux e4run` is alive (pid 1000888) and `nvidia-smi` reports 92% GPU utilisation, so per the F5/F6 rule nothing was launched. No v5 outputs, no P1-P3 evaluation, no REPORT "v5 (trim)" section. G-A part 1 stays NOT met (v4, 47.5% at k=10, 72.9% at k=20); v5 is still pre-registered and unrun. Re-queue once `e4run` exits (and E5 has run); commands are in the E6 entry above.

## 2026-12-12: Twenty-fifth tech-lead audit — open (owner: Shreev)
- **State found:** `ruff check .` and `ruff format --check .` are green. The filtered pytest run (`-m "not slow and not gpu"`) still **aborts at collection** on `tests/test_data_stack.py`, `test_etl.py` and `test_synth_dag.py`: `.venv` is still on numpy 1.26.4 (pandas, pycolmap, pyrender and sam2 are also missing) because F1's re-sync waits for the live jobs. Module-level `pytest.importorskip("pyarrow")` does not skip a broken import, so F1 part 3 did not fully prevent the abort. With those 3 modules ignored: 1488 passed, 25 skipped, 3 xfailed, 8 failed. All 8 failures come from the environment: pyarrow in `test_admin`, `test_drift` x2 and `test_release` x2, both `test_env_consistency` checks (working as designed), and `test_mypy_clean`. Bare `mypy`: 438 errors in 82 files (numpy 1.26 stubs; 0 in F1's scratch venv). The code is not red, but the local env is.
- **Jobs alive:** `tmux e4run` is at 65/70 Synth scenes. The F7 run (`bench.match_v3_real run`, CPU, pid 1058783) runs outside tmux at 124/144 rows. Its code is in WIP commit `25d9302`.
- **Bookkeeping gap:** F3, F5 and F6 were ticked `[x]` after only a deferral line in GATES. E4 and E5 are still `[!]`, and v5 was never run. Wave 6 re-queues them and requires `[!]`, not `[x]`, on deferral.
- **Other findings:** E4 cannot meet its own "k in {3,5,10}" because Synth scenes have 6 views (k is {3,5,6}). This becomes a DEVIATIONS line in G2. The F7 CPU change in `countonce/recon/vggt.py` has no test (G1). PLAN §0.6's failure-source row says the geometry and association shares cannot be split without true cameras. SparseCount-Synth has true cameras, so G7 can measure the split on val.
- **Queued (G1-G7 + Z-MORNING-3, local `TASKS_OVERNIGHT.md`, untracked on purpose per PLAN §0.1 rule 6):** collection robustness and a vggt CPU-branch test, E4 finalize, the `.venv` re-sync (with a torch-version guard), F7 finish plus `baseline-v3` on SparseCount test, E5 run, v5 run with P1-P3, and the failure-source split on Synth val. The GPU tasks run one at a time in the order G2 → G3 → G4 → G5 → G6 → G7.
- **Not queued (same as the 24th audit):** CountGD/CountGD++ and VGGT-Omega/VGG-T3 adapters (gated weights), OneScene-Bench (images not published), RGBD-VideoCount/VideoCount (downloads not checked), Moon-tier datasets (WGISD loader still says "TODO: verify", Moon tier), pilot, and demo video.
- **Owner actions (agents can't do these; not queued):** capture day H1 (unblocks G-C, A13, P1-P5 and the real part of G4), interviews H3, professor meeting H4, Modal credentials and spend cap, `VERCEL_TOKEN` and deploys, the G-B stranger test, the Fuji A14 decision, accepting or overriding G-A part 1 after the v5 result (G6), the pre-push history decision and secret scan, the VLM/Claude key for B2, the privacy model file, the FruitNeRF `fruits.obj` extract, keep-or-delete for `docs/design-refs/qa-2026-12-12/` and `./jobs.db`, gated downloads (VGGT-Omega, CountGD++), and the 2-minute demo video. If you prefer to run the `.venv` re-sync yourself, use the F1 command above once `e4run` and the F7 run have exited.
- 2026-12-12 (G2): E4 still running, 68/70 scenes in `runs.csv.partial` (tmux e4run alive, pid 1000888). Nothing changed; no submissions or scores written. Re-queue G2 after it exits.
- 2026-12-12 (G3): `.venv` NOT re-synced; `tmux e4run` (`bench.sparsecount_synth run`, pid 1000888) is still alive at 68/70 scenes, so the precondition fails. No dry-run, no install, no tests changed. Re-queue G3 once it exits; command and torch-2.11 guard are in the F1 entry above. `[!]`
- 2026-12-12 (G4, F7 partial): Real-tree half DONE: all 144 v3 runs ok (0 errored), `bench.match_v3_real report` run, CSVs whitelisted, REPORT "v3 on real trees" added. Headline: v3 does not beat v2/v4 on real trees (tracks v2 within 0.13 MAPE at every k; better than v4 only at k=3; worse than v4 at k=20, +1.14 [0.58, 1.73]). This is real-data evidence for G4, not the G4 decision (needs H1). SparseCount-Synth test half NOT done: `tmux e4run` (pid 1000888) still alive at 68/70 scenes, no complete recon cache, so no `baseline-v3` submission and the test split was not read. G4 and F7 stay `[!]`; re-queue the `baseline-v3` submission after G2 finishes.
- 2026-12-12 (G5): E5 NOT run. `e4run` has now exited (log: `done [6720, 0, 0]`, 70/70) and the GPU is idle, but G2 (E4 finalize: rename to `runs.csv`, submit, scoring) and G3 (`.venv` re-sync, still numpy 1.26.4) have not been done, and G5 requires G3 so the run uses the synced env. Nothing launched, no env changed. Re-queue order: G2, then G3 (both are now unblocked), then G5. `[!]`
- 2026-12-12 (G7): Failure-source split on SparseCount-Synth val NOT run. Preconditions fail: G6 is still in progress (`tmux v5run`, `bench.v4_loso run --config configs/pivot_a_v5.yaml`, pid 1079526, 150% CPU) and the task is ordered after G6 with the one-GPU-job rule. G2/G3 (E4 finalize, `.venv` re-sync) are also outstanding. There is also no SparseCount adapter yet: `bench/failure_sources.py` has only `tiny_scene_bundle` and `synth_bundle`, so G7 needs a new `sparsecount_bundle` builder (rendered cameras/depth/instance IDs -> `SceneBundle`, frozen E4 detector cache for the real-detection arm, val split only, k in {3,5,6}) plus the 2-scene CPU fixture test, then the run, figure, REPORT section and STATUS §0.6 update. Nothing launched, no files changed besides this line. Re-queue after G6 exits. `[!]`

## 2026-12-12: Z-MORNING-3 refresh (G1-G7) — open (owner: Shreev for G-B/G-C; next session for G2-G7)
- **Gates:** G-A part 1 NOT met (v4 47.5% at k=10, 72.9% at k=20; v5 running, no result). G-A part 2 moot and unscored (E4 run exited 70/70, finalize/score not done). G-B not measured. G-C not measured. G4 partial: real-tree half done (v3 does not beat v2/v4 on real trees), `baseline-v3` on Synth test not submitted, decision needs H1.
- **G1 `[x]`** done. **`[!]` with reason:** G2 (E4 finalize never run after `e4run` exited), G3 (`.venv` not re-synced; blocked on `e4run` when tried, still numpy 1.26.4), G4 (test half waits on G2), G5 (needs G2 and G3), G6 (`tmux v5run` pid 1079526 still running `bench.v4_loso run`; 356 rows, 91 ok / 265 error, mostly `ERR_MOVING_SCENE` on synthetic lemon, not interpreted), G7 (waits on G6; no SparseCount bundle adapter).
- **Not committed on purpose:** `results/v5/loso_grid.csv` is rewritten by the live `v5run`; commit after it exits.
- **Owner-only checklist:** H1 capture day, H3 interviews, H4 professor meeting, Modal credentials and spend cap, `VERCEL_TOKEN` and deploys, G-B stranger test, Fuji A14 decision, accept or override G-A part 1 after v5, pre-push history decision and secret scan with gitleaks, VLM/Claude key for B2, privacy model file, FruitNeRF `fruits.obj`, gated downloads, keep-or-delete `docs/design-refs/qa-2026-12-12/` and `./jobs.db`, demo video; optionally the `.venv` re-sync (F1 command). Full text: `docs/MORNING_SUMMARY.md`.

## 2026-12-12: Z-MORNING-4 (ERR_MOVING_SCENE fix, G2-G7 in order) — open (owner: Shreev for G-B/G-C; next session for G6 P1-P3 and G7 write-up)
- **ERR_MOVING_SCENE fixed (`fe101b5`):** the first v5 grid refused 403 of 583 static FruitNeRF runs. Cause: the v4 grid predates the A4 check, and A4 counted pose-noise refusals as motion. Refusal now needs a pose-consistent static majority (median residual of 3+-view tracks at most 0.15 box sizes); v5 runs with `static_check: warn` for parity with v4. Regression tests in `tests/test_static_scene.py`; DEVIATIONS "G6". Poisoned `results/v5/` wiped (33 GB). Limit: with about 1 deg or more of pose noise, real motion is also only warned.
- **G2 `[x]` (`ab71db2`):** E4 scored 79/79 test scenes at k=5 (`bench/sparsecount/submissions/scores.csv`, `results/sparsecount_synth/runs.csv`, 6720 runs, 0 errored). countonce-v4 MAPE 131% [101, 164] vs Max 95%, Median 81%; v4 with true cameras 126%, so the detector dominates on Synth. **G-A part 2: NOT met.** REPORT "SparseCount test split, all methods (E4, k=5)"; DEVIATIONS "G2".
- **G3 `[x]`:** `.venv` repaired with targeted installs (numpy 2.5.5, pandas, pycolmap 4.2.1), keeping torch 2.11+cu128 because a full `uv sync --frozen` would install torch 2.15 from PyPI and risk the Blackwell GPU (the F1 entry allows this). Freeze before the change: kept in the session scratchpad only. Filtered pytest: 1527 pass, 0 environment failures; the 4 change-caused failures were fixed (`b963700` and the amended G2 commit).
- **G5 `[x]` (`4494f81`):** E5 ran on all 3 real trees. Incremental drifts to +118/+222/+166 above batch at k=12; the gap equals the stale-object count in 36/36 rows (`results/incremental_vs_batch.csv`). The A5 "within 1 of batch" criterion fails on real data. Cause: stale objects stay counted by design. Fix candidate in `docs/archive/TOP_1_PERCENT_ROADMAP.md`, not run. Also fixed the harness's mid-run GPU check, which mistook its own model memory for another job.
- **G4 `[x]` (`a32b875`):** frozen v3 v002 run once on SparseCount test with E4's cached inputs (840 runs, 0 errored): MAPE 432% [325, 550], within a few points of Sum in every Synth domain. Together with F7 (real trees): v3 does not beat v4 anywhere outside its own synthetic val. Real-data evidence for G4, **not the G4 decision** (needs H1).
- **G6 clean-start check (first 20 grid rows, all `fruitnerf_real_tree_01`, k 3-20):** 20/20 `ok`, 0 `ERR_MOVING_SCENE`. 11 of 20 carry the new noisy-camera `moving_objects` warning and 0 carry the refusal-level message, so even under the product default `static_check: refuse` the fixed engine would have refused none of them (the old rule refused 44 runs on this tree). Read from `results/v5/loso_grid.csv` and each run's `result.json`; the grid is not committed until the run ends.
- **G6 in progress:** `tmux v5run` launched 15:22 with the five commands from the E6 entry chained (`logs/v5_run.log`, ends with `V5_PIPELINE_DONE`). Measured about 0.6 grid rows/min over the first hour (35 rows, all ok), so expect about 18 h for the 648-row grid plus the 144-run Pivot A step. **P1-P3 not evaluated; G-A part 1 stays NOT met.** When `V5_PIPELINE_DONE` is in the log: read `results/pivot_a_v5/per_tree.csv` (P1: apple k=20 <= apple k=10 + 0.10) and `results/pivot_a_v5/before_after.csv` (P2: co_v4_vggt k=20 mean <= 62.9; P3: k=3/5/10 <= 68.1 / 60.6 / 50.5); success only if all three; commit the whitelisted v5 files and add REPORT "v5 (trim)". If the chain fails, `logs/v5_run.log` shows which step; every step is resumable.
- **G7 queued behind G6:** code done and tested (`0b28eb2`: `sparsecount_bundle`, 2-scene CPU fixture test, `scripts/run_failure_sources.py sparsecount`, val only, k in {3,5,6}). A detached chain starts `tmux g7run` after `v5run` exits (`logs/g7_failure_sources.log`, writes `results/failure_sources_sparsecount{.json,_rows.csv}`). Its estimated-geometry arm is a perturbed oracle (1 deg, 3% translation, 4% depth scale), not VGGT, because the VGGT recon lives on a different pixel grid than the fixture oracle; this is stated in the output note. Smoke run (2 val scenes, k=3) is consistent with E4: oracle detections remove 27-31 of 28-32 MAE, oracle geometry 1-5. Not a result; the full run decides.
- **Phase 1-2:** `scripts/scout_intel.py` (zero model tokens) wrote `docs/intel/{papers_3d_counting,oss_benchmarks,design_benchmarks}.md`; `docs/archive/TOP_1_PERCENT_ROADMAP.md` ranks 5 falsifiable G-A upgrades with ablation commands, 5 product upgrades and a `web/` cut list (copy at `~/countonce-ui/docs/UI_BRIEF.md`, uncommitted in that worktree). `web/` untouched.

## Correction (2026-12-12, top-1% review): G2 known-camera comparison

The G2 entry above compares countonce-v4 on all 79 test scenes (131%, includes the 9 FruitNeRF scenes) with
known-camera v4 on the 70 Synth scenes only (126%), and concludes the detector dominates. On the same 70 Synth scenes
(`bench/sparsecount/submissions/synth_only_pooled.csv`, `scripts/pool_synth_scores.py`) v4 is 140.1% and known-camera
v4 125.6% (v2: 224.5% to 129.8%), so geometry is a real error source; known-camera v4 still stays above Max (97.3%)
and Median (79.5%), so the detector still bounds the score. G-A part 2 remains **NOT met**; no number in the G2
scores changes. REPORT E4 and paper §8 are corrected; the G2 entry is left as written (append-only log).


## 2026-12-12: G6 and G7 outcomes (v5 negative, failure-source split on Synth val) — closed (owner: Shreev for accepting the G-A part 1 outcome)
- **G6 `[x]`, v5 negative result, not adopted.** The `v5run` chain finished (`V5_PIPELINE_DONE`): LOSO grid 648/648 rows ok, Pivot A 864/864 ok, all with `v4_trim_frac: 0.25`. Pre-registered rule (`configs/pivot_a_v5.yaml` header): **P1 fails**, apple 17.0% at k=10 vs 101.0% at k=20 (bound 27.0%, `results/pivot_a_v5/per_tree.csv`); **P2 passes**, k=20 9-scene mean 60.0% <= 62.9%; **P3 passes**, 64.7 / 57.8 / 46.8 <= 68.1 / 60.6 / 50.5 (`results/pivot_a_v5/before_after.csv`). Success needed all three. No second candidate inside this registration. REPORT "Pivot A v5", paper section 15.
- **G-A part 1: NOT met** (unchanged). v5 k=20 (60.0%) is above k=10 (46.8%). Against Max it is better at every k but the k=20 CI includes 0 ([-32.3, +48.4] points); against Sum it is worse at k=3 and not better at k=5 or k=10 (CIs include 0) (`results/pivot_a_v5/finding.json`). The live product stays on v2 and the evaluated engine on v4. Accepting or overriding this outcome is the owner's call.
- **G7 `[x]`, SparseCount-Synth val failure sources** (`tmux g7run`, exit 0 at 23:36; `results/failure_sources_sparsecount{.json,_rows.csv}`, 77 scenes x k 3/5/6, test untouched). v4 full MAE 33.1: oracle detections remove 21.9 (66%), perturbed-oracle geometry 7.3 (22%); v2 45.0: 28.2 and 17.3. The detector is the larger error source, geometry the second, and geometry error shows up as duplicates (v4 with oracle detections: 13.7 duplicates per cell with estimated geometry vs 1.8 with oracle). The geometry arm is a fixed perturbation, not VGGT. REPORT "Failure analysis / SparseCount-Synth validation split", paper section 8.
- **Housekeeping:** `bench.v4_loso select` rewrote `configs/pivot_a_v5.yaml` and dropped its comment header; the header is restored verbatim above the new `folds:` (YAML content identical to what select wrote). `tests/test_k20_regression.py` now accepts either no folds (before the run) or 9 folds whose cells and settings match the grid. `.gitignore` also whitelists v5 `before_after.csv` and `cost.csv` (parity with v4) and the two G7 outputs. Runs came from a dirty tree at `0b28eb2` (the known chain limitation in the G6 entry above).
- **Next (no owner needed):** the queued GPU ablations (`docs/ABLATIONS_V6.md`, `scripts/queue_gpu_ablations.sh`): v6 closed-loop association against v4 and v5 under the same LOSO protocol, then CountGD++ on val, which is now the better-supported lever given G7.

## 2026-12-13: Gate log reconciled with the committed `results/pivot_a_v4/`; claims audit gap — open (owner: Shreev for the audit gap)
<!-- source: results/pivot_a_v4/before_after.csv (mape_v4 by k), results/pivot_a_v4/finding.json, bench/sparsecount/submissions/synth_only_pooled.csv (countonce-v4, baseline-max, k=5, n_scenes 70) -->
- **Checked committed, not pending:** `git ls-files results/pivot_a_v4` lists all 8 outputs (`apple_merges.csv`, `before_after.csv`, `cost.csv`, `finding.json`, `per_seed.csv`, `per_tree.csv`, `sweep.csv`, `v4_runs.csv`), so the v4 claims below need no "pending commit" marker. `web/content/pivot_a_v4/{finding.json,per_tree.csv}` and `web/content/sparsecount/synth_only_pooled.csv` are byte-identical to their committed sources.
- **Numbers re-read from those files:** v4 MAPE is **47.5% at 10 photos** and **72.9% at 20 photos** (`before_after.csv`, `mape_v4` at k=10 and k=20). On the 70 SparseCount-Synth scenes (k=5) v4 is **140.1%** against **97.3%** for Max (`synth_only_pooled.csv`). These match the G-A part 1 entry and the `/research` KPIs (which cite the same files).
- **Gate status, unchanged:** **G-A NOT met** (part 1: k=20 error above k=10; part 2: v4 above Max on Synth). **G-B NOT met** (not measured: no hosted worker, no stranger test). **G-C NOT met** (not measured: no own captures). The site says the demos use the default v2 matcher and that v4 has not replaced it because G-A is not met; that note now cites this file (`web/src/app/demo/page.tsx`).
- **Claims audit gap (needs the owner):** `python3 scripts/audit_claims.py` exits 1 in a clean checkout and 0 in `~/countonce`. The only findings are 9 files that `docs/REPORT.md` cites but that are ignored by `.gitignore` (`results/*`) and were never committed; they exist untracked in `~/countonce`. To close it, whitelist and commit them, or drop the citations from REPORT:
  `results/bench.csv`, `results/bench_synth_assoc_v3_capped.csv`, `results/calibration/coverage.csv`, `results/detector_limited/recall_rule.csv`, `results/detector_limited/variants.csv`, `results/failure_sources_fuji.json`, `results/failure_sources_fuji_rows.csv`, `results/synth_component_summary.csv`, `results/v3_capped_synth_eval.csv`.
  Not done here: the overnight rules forbid touching `results/`, and `docs/REPORT.md` is being edited in another worktree. Every path cited from `web/src` (25 paths) is committed.

## 2026-12-14: Q1 gpuq `v6_full` scored, v6 negative, not adopted — closed (owner: Shreev for accepting the G-A part 1 outcome)
<!-- source: results/pivot_a_v6_full/{before_after,per_tree,cost}.csv, results/pivot_a_v6_full/finding.json, results/pivot_a_v4/before_after.csv, results/pivot_a_v5/before_after.csv, results/v6_k20_diagnosis_full/mechanism_all_scenes.csv; rule: docs/ABLATIONS_V6.md §1 -->
- **Decision: `v6_full` fails the pre-registered rule; v6 is not adopted.** The queue step finished cleanly: LOSO grid 648/648 ok (`results/ablate_v6_full/`), Pivot A 864/864 ok (144 v6 rows, all `assoc: v6` with the registered settings). "Best" = the better of v4 and v5 at each k.
  - **P1 fails:** apple 21.6% at k=10 vs 94.3% at k=20 (bound 31.6%).
  - **P2 fails:** k=20 9-scene mean 60.5% needed <= 50.0% (best 60.0%, v5). It is 0.5 points worse than v5.
  - **P3 passes:** 65.1 / 58.2 / 48.5 <= 67.7 / 60.6 / 49.8 at k=3/5/10.
  - Mechanism check (not a gate): apple k=20 refused-union share 62.7%, target < 50%. Not met.
- **G-A part 1: NOT met** (unchanged). k=20 (60.5%) is above k=10 (48.5%). Apple and real trees 01 and 02 get worse by more than 10 points from k=10 to k=20. v6 beats Max at k=3/5/10 but the k=20 CI includes 0 ([-32.6, +47.2] points). It is worse than Sum at k=3, and the CIs include 0 at k=5 and k=10.
- **Cost:** 540 s per tree at k=20 vs 125.5 s for v4, mostly the confidence stage re-running the slower associator (496 s vs 97 s). Peak VRAM unchanged.
- **Provenance caveat:** the Pivot A step spanned 6 commits over 8 h (`24ab8dd` to `17431e7`, some dirty) while web and pruning branches were merged. The only engine changes on the v6 path were the singleton-pruning and depth pre-gate switches, both default off and absent from every run config. The LOSO grid ran at a clean `1deb36b`. The other five methods match the v4 sweep on 144/144 runs each.
- **Committed:** the whitelisted outputs in `results/pivot_a_v6_full/` (7 files), `results/ablate_v6_full/{config.yaml,loso_grid.csv,loso_folds.csv}`, `results/v6_k20_diagnosis_full/` (2 files), `docs/assets/pivot_a_v6_full.png`. `.gitignore` whitelists them (parity with v4 and v5). REPORT "Pivot A v6 full".
- **Still running, not scored here:** the single-switch arms (`v6_refine`, then `v6_msac`, `v6_noisegate`) in the gpuq chain. By the registration they are mechanism evidence only and can't be adopted. CountGD++ val (`countgdpp_pr`, `countgdpp_count`) and MapAnything finished after `v6_full` (`logs/gpu_ablations.log`) and are not part of Q1.

## 2026-12-14: Q4 oracle check scored: merging still needs work (owner: Shreev for the next-step call)
<!-- source: results/oracle/finding.json, results/oracle/summary.csv, results/oracle/paired.csv, results/oracle/oracle_boxes_audit.csv; rule: docs/REPORT.md "Pre-registration: Q4 oracle check, v4 and v6 with true boxes" (committed ef00f63 before any run) -->
- **Outcome by the registered rule: "merging still needs work"** (O1 fails, O2 fails, O3 passes). With true boxes and the
  same VGGT reconstructions, v4 is worse than Max on the same true boxes at every k on SparseCount-Synth val (+21.4 /
  +61.0 / +92.8 points at k = 5 / 10 / 20, CIs exclude 0), and its error rises with k (30.9 -> 69.0 -> 99.9; apple
  178.6 -> 387.7 from k = 10 to 20). True boxes remove 81% of v4's real-detection error at k = 5 (162.7 -> 30.9), so the
  detector is also the larger share of today's error, but it is not the only bottleneck.
- **v6 (scored with O1, O2 only): also "needs work".** Much better than v4 with true boxes (-67.0 [-80.4, -54.5] points
  at k = 20 on Synth) but still above Max at every k and rising from k = 5 to 20. Does not change Q1 (v6 not adopted).
- **Runs:** Synth 5544/5544 ok (77 val scenes re-rendered at 20 views on the same arc; test split not read). Apple
  77/80 new runs ok + 80 reused Pivot A real-detector rows.
- **Blocked/partial:** apple v6 true-box k = 20 has 1 of 4 view samples (random0). One run takes 631 s, over the queue's
  10-minute foreground-command limit, so random1, random2 and even were not run; listed in `finding.json`
  (`apple_missing_runs`), resumable with `python -m bench.oracle run --part apple`. It cannot change either outcome.
- **Data limit (permanent):** "true boxes from instance masks" is impossible on FruitNeRF: the Zenodo extract has only
  binary fruit masks (25 of 300 views), no instance masks or `fruits.obj` (as SC1). Apple uses the rebuilt fruit
  centres (287 vs 283 known) projected as spheres; pear, plum, lemon, peach, mango and the three real trees have no
  per-fruit truth and were not run.
- **Does not decide G-A** (defined on real detections). G-A status unchanged: NOT met.
- **Committed:** `results/oracle/{synth_runs,apple_runs_incomplete,summary,paired,per_scene,oracle_boxes_audit}.csv`,
  `finding.json`, `oracle_error_vs_k.png`; code `bench/oracle.py`, `countonce/detect/oracle.py`. REPORT "Q4 oracle check:
  results".

## 2026-12-15: Q3 detector comparison: CountGD++ wins by the registered rule (owner: Shreev, threshold call for Q5)
<!-- source: results/detector_comparison/finding.json, results/detector_comparison/synthetic_summary.csv, results/detector_comparison/real_v4_summary.csv, results/detector_comparison/real_v4_vs_pivot_a_gdino.csv, results/detector_comparison/timing.csv; rule: docs/REPORT.md "Pre-registration: Q3 detector comparison" (committed 6355bd7 before any run) -->
- **Outcome: CountGD++ wins** (W1, W2, W3 pass). SparseCount-Synth val F1 0.554 vs GroundingDINO 0.324 (+0.210 [0.165, 0.257]). FruitNeRF synthetic F1 0.627 vs 0.395. Real-tree v4 MAPE at the shared selected threshold 0.1: 139.8 vs 273.6 pooled (-133.8 [-165.4, -100.9]). SAM 3 fails W1 (SparseCount F1 0.103; nothing above the floor on two domains) and W3 (k = 20: +20.1 [12.6, 29.1] points).
- **Caveat that blocks a naive Q5:** the registered threshold (0.1, best F1 on the synthetic trees, the same for all three) over-counts after v4. CountGD++ at 0.1 is 84.7 [50.7, 120.6] points worse pooled than the Pivot A GroundingDINO rows at 0.3 (55.0); worse at k = 10/20, CIs include 0 at k = 3/5 (post-hoc comparison, outside the rule). Q5 must pre-register its threshold rule; `configs/detector_q3_winner.yaml` records 0.1 as selected, not as validated on real trees.
- **Cost (6000x4000, RTX 5070 Laptop):** GroundingDINO 1.38 s / 1883 MB, CountGD++ 1.51 s / 2160 MB, SAM 3 12.2 s / 3915 MB (masks on).
- **Runs:** detection on 462 + 150 + 75 photos per detector, all cached; 144/144 new real-tree v4 runs ok (48 per detector; GroundingDINO's selected threshold differed from Pivot A's 0.3, so it was re-run as registered). Deviations (sanitized real frames, `static_check: warn`): docs/DEVIATIONS.md "Q3".
- **Does not decide G-A** and changes neither the default detector nor the test split. G-A status unchanged: NOT met.
- **Committed:** `results/detector_comparison/` CSV/JSON outputs (whitelisted in `.gitignore`), `configs/detector_comparison.yaml`, `configs/detector_q3_winner.yaml`, `bench/detector_comparison.py`. Per-run directories (57 GB of sanitized photos) and the sanitized frame copies stay ignored.

## 2026-12-15: Q6 mask-based lifting scored: not adopted (owner: Shreev, nothing pending)
<!-- source: results/mask_lift/finding.json, results/mask_lift/before_after.csv, results/mask_lift/per_tree.csv, results/mask_lift/mask_stats.csv; rule: docs/REPORT.md "Pre-registration: Q6 mask-based lifting" (committed 4c77fb3 before any run) -->
- **Outcome: not adopted.** v4 with CountGD++ @ 0.1, mask arm (SAM 3 box-prompted masks for the lifting point, mask centroid for triangulation) against the box arm (Q3 winner as committed), nine Pivot A scenes, LOSO fold cells, nothing re-tuned. The rule needed lower nine-scene MAPE at k = 10 and k = 20. Result: 107.7% vs 107.2% at k = 10 (advantage -0.5 [-1.9, +0.7]) and 247.4% vs 246.2% at k = 20 (-1.3 [-2.2, -0.3]), so the mask arm is slightly worse at both.
- **Why it does nothing:** the median mask centroid is 6% of the box size from the box centre (p90 12%), well inside v4's gates (epipolar 0.25, reprojection 0.5 box sizes), and no mask was empty (23,733 detections). The over-count that grows with k is the same in both arms.
- **For Q5:** use box lifting (`masks: none`, `v4_centre: box`). Default config unchanged.
- **Runs:** 240/240 new runs ok (96 synthetic box, 144 mask) plus 48 reused Q3 real-tree box rows; SAM 3 masks for 225 photos (median 3.3 s/photo, peak 3.7 GB). Deviations: docs/DEVIATIONS.md "Q6".
- **Does not decide G-A.** G-A status unchanged: NOT met.
- **Committed:** `results/mask_lift/` CSV/JSON/PNG (whitelisted in `.gitignore`), `configs/mask_lift.yaml`, `bench/mask_lift.py`; code `countonce/detect/masks.py` (`Sam3TrackerMaskProducer`), `countonce/lift.py`, `countonce/merge/triangulate.py` (`V4Config.centre`). Per-run directories, sanitized copies and the mask cache stay ignored.

## 2026-12-15: Q5 final Pivot A rerun: G-A part 1 NOT met (owner: Shreev, accept or override)
<!-- source: results/pivot_a_q5/finding.json (gate_ga_part1, by_k, sweep_check), results/pivot_a_q5/before_after.csv, results/pivot_a_q5/per_tree.csv, results/pivot_a_q5/thresholds.json, results/pivot_a_q5/loso_thresholds.csv; rule: docs/REPORT.md "Pre-registration: Q5 final Pivot A rerun" (committed 797ac24 before any run) -->
- **Stack, run once:** CountGD++ (Q3 winner), box lifting (Q6 not adopted), VGGT, v4 at its committed LOSO folds. The detector threshold was the only tuned quantity, picked per held-out scene by LOSO on v4 from {0.1, 0.2, 0.3, 0.4}. It came out at **0.4 for all nine scenes**, the top of the grid, and the grid was not extended. Sum, Max, Median, Tracking and v6 `full` used the same detections. 864/864 scored runs ok; the Sum count equals v4's detection count on 144/144 units.
- **v4 MAPE:** 57.4 / 47.2 / 45.7 / 94.5% at k = 3 / 5 / 10 / 20. Max: 73.9 / 73.0 / 70.3 / 66.8%. Sum: 47.5 / 52.3 / 102.2 / 281.2%.
- **G-A part 1: NOT met.** (i) **fails**: k = 20 (94.5%) is above k = 10 (45.7%); only 3 of 9 scenes have k = 20 <= k = 10. (ii) **fails** on 2 of its 6 checks:
  - vs Sum at k = 5: 2 of 9 scenes, +5.2 points, CI [-17.2, +34.4].
  - vs Max at k = 20: 5 of 9 scenes, -27.7 points, CI [-91.8, +29.0].
  - Pass: Max at k = 5 (9/9, [+16.8, +35.6]) and k = 10 (6/9, [+0.7, +46.4]); Sum at k = 10 (6/9, [+6.7, +111.4]) and k = 20 (8/9, [+93.8, +287.2]).
- **G-A part 2:** not re-scored (Q5 does not touch the SparseCount-Synth test split). It stays NOT met (G2, GroundingDINO). **G-A: NOT met.**
- **v6 (reported, not adoptable):** 57.3 / 46.5 / 43.7 / 64.8%. It is 29.7 points better than v4 at k = 20 ([+8.7, +53.0], 6 of 9 scenes) but would also fail part 1: k = 20 is above k = 10, Sum at k = 5 is 2/9, and the Max CI at k = 20 includes 0.
- **What changed vs A2** (different detections, descriptive): v4 improved at k = 3, 5, 10 (65.1 / 57.6 / 47.5% to 57.4 / 47.2 / 45.7%) and got worse at k = 20 (72.9% to 94.5%). The duplicate growth with k is still the failure.
- **Committed:** `results/pivot_a_q5/` (CSV, JSON, PNG; whitelisted in `.gitignore`), `configs/pivot_a_q5.yaml`, `bench/pivot_a_q5.py`, `tests/test_pivot_a_q5.py`. REPORT "Q5 final Pivot A rerun: results". DEVIATIONS "Q5": threshold at the grid edge, and the run was made from a tree with scheduling-only edits. Per-run directories (56 GB) and sanitized copies stay ignored.
- **Owner call:** accept "G-A part 1 not met" or override. The live product stays on v2 and the evaluated engine on v4. Whether a threshold above 0.4 should be registered is a new experiment, not part of Q5.

## 2026-12-15: Q7 SAM 3 video tracking baseline scored: a baseline row, no gate (owner: Shreev, nothing pending)
<!-- source: results/sam3_video/finding.json (status_counts, by_k), results/sam3_video/summary.csv, results/sam3_video/per_unit.csv, results/sam3_video/cost.csv; rule: docs/REPORT.md "Pre-registration: Q7 SAM 3 video tracking baseline" (committed 544b3b6 before any run) -->
- **What ran:** SAM 3 video (`facebook/sam3`, frozen `Sam3VideoConfig` defaults, bfloat16, one noun phrase per scene), counting unique track ids on the 36 Pivot A `even` sequences (nine scenes x k = 3, 5, 10, 20), using the same sanitized photos in the same order as Q5. 34 ok, 2 oom (apple and lemon at k = 20), 0 timeouts. It is a baseline row only, never the CountOnce method.
- **MAPE:** 79.5 / 71.4 / 50.7% at k = 3 / 5 / 10 (9 of 9 scenes) and 69.6% at k = 20 (7 of 9). v4 on the same units: 57.6 / 47.5 / 44.9 / 80.2%. Tracking (ByteTrack on CountGD++): 52.7 / 49.0 / 72.5 / 129.9%.
- **v4 vs SAM 3 video:** better at k = 3 (8 of 9, +21.9 [+11.2, +35.3]) and k = 5 (9 of 9, +23.9 [+15.2, +32.7]). At k = 10 (4 of 9, [-22.5, +33.6]) and k = 20 (4 of 7, [-73.8, +39.0]) the CIs include 0.
- **Why:** few fruit per photo at the default 0.5 score, and none at all on the mango and plum renders (about 100% error at every k). On the real trees no track was ever merged or removed, so the count grows with k (tree 02: 40 to 267, true 113).
- **Cost:** 3.5-9.8 s per frame. Up to 315 live tracks. Peak memory went above the 8 GB card on three units (shared-memory spill) and hit a CUDA out-of-memory on two.
- **CountVid:** not run (no code or weights in this environment). DG-Net: not run.
- **Committed:** `results/sam3_video/` (CSV, JSON, PNG; whitelisted in `.gitignore`), `configs/sam3_video_q7.yaml`, `bench/sam3_video_q7.py`, `bench/baselines/sam3_video.py`, `tests/test_sam3_video.py`. REPORT "Q7 SAM 3 video tracking baseline: results" and a baseline line under the Q5 table. DEVIATIONS "Q7". `/research` shows the row as a baseline.

## 2026-12-16: Q9 `v7` singleton pruning scored: not adopted, no gate (owner: Shreev, nothing pending)
<!-- source: results/pivot_a_v7/finding.json (adoption, checks, by_k, false_drops, gate_ga_part1_descriptive_only), results/pivot_a_v7/before_after.csv, results/pivot_a_v7/per_tree.csv, results/pivot_a_v7/cells.json, results/pivot_a_v7/loso_cells.csv; rule: docs/REPORT.md "Pre-registration: Q9 v7 singleton pruning" (committed 71c7e98 before any run) -->
- **What ran:** `v7` = Q5's v4 (CountGD++ at 0.4, box lifting, VGGT, v4 fold cells) + visibility-gated singleton pruning from `feat/gate-ga-pruning`. The two decision quantities (`min_clear_views`, `max_support_frac`) were picked per held-out scene by LOSO over 16 cells (including `off` = v4). One audit run per Q5 unit (144/144 ok), replayed exactly per cell. Checks: replay = run decisions 144/144, v4 count = Q5 v4 144/144, detections = Q5 Sum 144/144, pipeline rerun at the selected cell = replay 36/36.
- **Selected cells:** `max_support_frac` 0.95 (grid top) in all nine folds; `min_clear_views` 2 in six, 3 in three. No fold picked `off`.
- **MAPE, v7 / v4 / v6:** 58.7 / 57.4 / 57.3% at k = 3, 49.1 / 47.2 / 46.5% at k = 5, 47.5 / 45.7 / 43.7% at k = 10, 79.8 / 94.5 / 64.8% at k = 20. v7 vs v4 at k = 20: +14.7 points, 6 of 9 scenes, CI [+2.9, +26.2]. v6 beats v7 at every k.
- **False drops (synthetic, selected cells, four samples):** 177 of 180 / 575 of 592 / 1,300 of 1,340 / 1,882 of 1,980 pruned detections lie on a true fruit at k = 3 / 5 / 10 / 20 (98.3 / 97.1 / 97.0 / 95.1%; an upper bound on fruit lost). Real trees: 0 / 15 / 75 / 319 detections pruned.
- **Adoption: NOT adopted.** (a) fails (worse than v4 at k = 10); (b) holds (+1.4 and +1.9 points at k = 3 and 5); (c) fails (95.1% on-fruit at k = 20, limit 50%). v4 stays the evaluated engine; no `v7` config is committed.
- **Gate G-A part 1: not applicable to v7.** v7 is tuned on the nine Pivot A scenes, so it is never recorded as passing G-A part 1. Descriptive only: (i) would fail (79.8% at k = 20 > 47.5% at k = 10); (ii) would fail Sum at k = 5 and Max at k = 20. The Q5 v4 decision (G-A part 1 NOT met) is unchanged.
- **Committed:** `results/pivot_a_v7/` (CSV, JSON, PNG; whitelisted in `.gitignore`), `configs/pivot_a_v7.yaml`, `bench/pivot_a_v7.py`, `tests/test_pivot_a_v7.py`, the pruning in `countonce/merge/visibility.py`. REPORT "Q9 v7 singleton pruning: results". DEVIATIONS "Q9". Per-run directories and dataset copies stay ignored.

## 2026-12-16: Q10 final integration and ship-readiness check — closed (owner: Shreev for the claims audit gap)
- **Merged** `chore/q10-polish` (hygiene, dead-code cleanup, README front page) into `overnight/20261211` with no conflicts and no change to any Q5, Q7 or Q9 result file. Its three unpublished commits had AI co-author trailers; the messages were rewritten without them before the merge (trees identical).
- **README** headline tables now read from the Q5, Q7 and Q9 finding files, with the Q7 and Q9 rows named (SAM 3 video tracking baseline; v7 singleton pruning). `docs/INTERVIEW_PREP.md` #8 and #11 reflect the Q4 oracle result.
- **Website:** `/research` gains "What the study queue settled" (Q3, Q4, Q5, Q6, Q9) after the Q7 SAM 3 video baseline, every number read from `web/content/` copies made by `npm run sync:results`. `/about` no longer says CountGD++ or v6 are pending.
- **Archived** root `TASKS_LANE_A.md`, `TASKS_LANE_B.md` and `DEVIATIONS.md` to `docs/archive/` (no test or script reads them at the root).
- **Hygiene found during verification:** the Q7 `results/sam3_video/runs.csv` OOM tracebacks carried an absolute checkout path (failed `test_no_personal_paths_in_tracked_text`); the two error cells are now repo-relative, every other cell unchanged. `bench/mask_lift.py` and `bench/pivot_a_q5.py` were not `mypy --strict` clean; fixed with annotations only.
- **Verification:** fast pytest suite 0 failures, `ruff check` clean, `mypy` clean, `scripts/audit_claims.py` ok, `web` vitest all passing, `npm run build` ok.
- **Still open (not Q10 scope):** the claims audit passes in this checkout but not in a clean clone; REPORT cites eleven result files that exist locally and are not committed (see the 2026-12-13 "claims audit gap" entry). Committing them is an owner call.
