#!/usr/bin/env bash
set -euo pipefail
# Apply the trained scene classifier to DEFRA tiles -> rewrite manifest scene.
CFG=${1:-configs/defra.yaml}
D="$(cd "$(dirname "$0")" && pwd)"; g(){ python "$D/_cfg.py" "$CFG" "$1"; }
MAN="$(g paths.manifest)"
python -m e2e_dem_gf.scene.infer --ckpt "$(g scene_model.ckpt)" \
  --prep_root "$(g paths.prep_root)" --manifest "$MAN" --out_manifest "$MAN" \
  --batch_size "$(g scene_apply.batch_size)" --workers "$(g scene_apply.workers)"
