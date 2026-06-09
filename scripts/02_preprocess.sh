#!/usr/bin/env bash
set -euo pipefail
# Parallel, resumable: project (GPU) + GT-DEM (CPU) + scene per tile -> manifest.csv
CFG=${1:-configs/defra.yaml}
CLEAN=${2:-}            # pass "clean" as 2nd arg to wipe caches first
D="$(cd "$(dirname "$0")" && pwd)"; g(){ python "$D/_cfg.py" "$CFG" "$1"; }
python -m e2e_dem_gf.data.preprocess \
  --raw "$(g paths.raw_dir)" --out "$(g paths.prep_root)" \
  --pixel_size "$(g projection.pixel_size)" --rho "$(g projection.rho)" \
  --workers "$(g preprocess.workers)" --gpu_chunk "$(g preprocess.gpu_chunk)" \
  --scene "$(g preprocess.scene)" --ground_classes "$(g preprocess.ground_classes)" \
  ${CLEAN:+--clean}
echo "[ok] preprocess done."
