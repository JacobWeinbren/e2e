#!/usr/bin/env bash
set -euo pipefail
CFG=${1:-configs/defra.yaml}
D="$(cd "$(dirname "$0")" && pwd)"; g(){ python "$D/_cfg.py" "$CFG" "$1"; }
OUT="$(g paths.out_dir)"
# prefer the stage-2 theta-fitted model, then best generator, then last
if [ -n "${2:-}" ]; then CKPT="$2"
elif [ -f "$OUT/best_theta.pt" ]; then CKPT="$OUT/best_theta.pt"
elif [ -f "$OUT/best.pt" ]; then CKPT="$OUT/best.pt"
else CKPT="$OUT/last.pt"; fi
echo "[evaluate] using checkpoint: $CKPT"
python evaluate.py --config "$CFG" --ckpt "$CKPT"
