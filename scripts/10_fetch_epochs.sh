#!/usr/bin/env bash
# CHANGES #57: fetch ADDITIONAL survey years for the SAME footprint as an
# existing cache (multi-epoch pairs for the temporal prior).
#   bash scripts/10_fetch_epochs.sh configs/defra_tp.yaml /root/uk_prep [--dry_run]
# Then: 02_preprocess + 05_stratify on the new raw files, and finally
#   python scripts/11_pair_epochs.py /root/uk_prep
# Note: FULL national 2015-2023 is multi-terabyte; --cells_from keeps the
# fetch to your cache's cells and download.max_gb caps the total.
set -euo pipefail
CFG=${1:-configs/defra_tp.yaml}
CACHE=${2:-/root/uk_prep}
EXTRA=${3:-}
D="$(cd "$(dirname "$0")" && pwd)"; g(){ python "$D/_cfg.py" "$CFG" "$1"; }
python -m e2e_dem_gf.data.download_defra \
  --out "$(g paths.raw_dir)" --years "$(g download.years)" \
  --max_gb "$(g download.max_gb)" --max_tiles "$(g download.max_tiles)" \
  --min_per_grid "$(g download.min_per_grid)" \
  --workers "$(g download.workers)" \
  --cells_from "$CACHE" $EXTRA
echo "[10] next: bash scripts/02_preprocess.sh $CFG && bash scripts/05_stratify.sh $CFG"
echo "[10] then: python scripts/11_pair_epochs.py $CACHE"
