#!/usr/bin/env bash
set -euo pipefail
# Stage 2 (learnable-theta extension): fit per-pixel theta on the FROZEN trained
# generator. Skips automatically if learn_threshold is false (paper scalar-theta).
CFG=${1:-configs/defra.yaml}
python fit_threshold.py --config "$CFG"
echo "[ok] threshold fit done."
