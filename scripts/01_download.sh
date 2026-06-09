#!/usr/bin/env bash
set -euo pipefail
CFG=${1:-configs/defra.yaml}
D="$(cd "$(dirname "$0")" && pwd)"; g(){ python "$D/_cfg.py" "$CFG" "$1"; }
python -m e2e_dem_gf.data.download_defra \
  --out "$(g paths.raw_dir)" --years "$(g download.years)" \
  --max_gb "$(g download.max_gb)" --max_tiles "$(g download.max_tiles)" \
  --min_per_grid "$(g download.min_per_grid)" \
  --workers "$(g download.workers)"
