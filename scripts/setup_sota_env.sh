#!/usr/bin/env bash
# Build .venv-sota for CountGD++ and MapAnything WITHOUT touching .venv.
#
# .venv holds the cu128 torch the 8 GB laptop RTX 5070 needs and numpy 2 + pyarrow; installing the
# SOTA requirements into it would pull transformers<4.50 (CountGD++) and whatever MapAnything pins.
# Instead .venv-sota is a fresh venv whose .pth file appends .venv's site-packages: torch, numpy,
# countonce and everything else are shared read-only, and only the extra packages land in
# .venv-sota (they shadow .venv's copies inside .venv-sota only). Constraints keep pip from
# replacing torch or numpy. Safe while a GPU job runs: network + disk only, no CUDA.
#
#   bash scripts/setup_sota_env.sh            # idempotent
#   .venv-sota/bin/python -m bench.ablate_sota smoke   # first real forward pass (needs the GPU)
set -euo pipefail
cd "$(dirname "$0")/.."
BASE_SITE=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
PYVER=$(.venv/bin/python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
[ -x .venv-sota/bin/python ] || python3 -m venv .venv-sota
SOTA_SITE=$(.venv-sota/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "$BASE_SITE" > "$SOTA_SITE/countonce_base_venv.pth"
TORCH=$(.venv/bin/python -c 'import torch; print(torch.__version__)')
NUMPY=$(.venv/bin/python -c 'import numpy; print(numpy.__version__)')
CONSTRAINTS=$(mktemp)
printf 'torch==%s\nnumpy==%s\n' "$TORCH" "$NUMPY" > "$CONSTRAINTS"
echo "[sota] python $PYVER, sharing torch $TORCH and numpy $NUMPY from .venv"
PIP=(.venv-sota/bin/python -m pip install --quiet --constraint "$CONSTRAINTS")
# CountGD++ (HF nikigoli/CountGDPlusPlus model card requirements; inference code ships in the repo)
"${PIP[@]}" "transformers<4.50" timm addict "yapf==0.40.1" termcolor pycocotools safetensors huggingface_hub
# MapAnything (Apache-2.0 code), editable from a pinned clone outside git
mkdir -p third_party
if [ ! -d third_party/map-anything ]; then
  git clone --depth 1 https://github.com/facebookresearch/map-anything third_party/map-anything
fi
"${PIP[@]}" -e third_party/map-anything
rm -f "$CONSTRAINTS"
.venv-sota/bin/python - <<'PY'
import numpy, torch, transformers, mapanything  # noqa: F401
print(f"[sota] ok: torch {torch.__version__} numpy {numpy.__version__} transformers {transformers.__version__}")
PY
git -C third_party/map-anything rev-parse HEAD > third_party/map-anything.REV
echo "[sota] map-anything @ $(cat third_party/map-anything.REV)"
