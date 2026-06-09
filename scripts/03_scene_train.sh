#!/usr/bin/env bash
set -euo pipefail
# Download OpenGF from Google Drive (resumable; 4 prime sub-folders = labels),
# then train the terrain-scene classifier. The downloader skips files already
# on disk, so re-running this resumes a quota-interrupted download.
CFG=${1:-configs/defra.yaml}
D="$(cd "$(dirname "$0")" && pwd)"; g(){ python "$D/_cfg.py" "$CFG" "$1"; }
ODIR="$(g scene_model.opengf_dir)"; CKPT="$(g scene_model.ckpt)"
python -m e2e_dem_gf.data.download_opengf \
  --url "$(g scene_model.opengf_drive_url)" --out "$ODIR" --verify
python -m e2e_dem_gf.scene.train \
  --opengf_dir "$ODIR" --label_source "$(g scene_model.label_source)" \
  --num_classes "$(g scene_model.num_classes)" --ground_class "$(g scene_model.ground_class)" \
  --out "$(dirname "$CKPT")" --cache "$(g scene_model.cache)" \
  --size "$(g scene_model.size)" --n_views "$(g scene_model.n_views)"
