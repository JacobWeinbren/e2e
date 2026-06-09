#!/usr/bin/env bash
set -euo pipefail
# Build the train/val split: 5-10 val/scene + 25%/scene train pool, with the
# chosen sampling mode (weighted = equal per-scene probability each epoch).
CFG=${1:-configs/defra.yaml}
python - "$CFG" << 'PY'
import sys, csv, yaml
from e2e_dem_gf.data.stratify import write_split
cfg = yaml.safe_load(open(sys.argv[1])); P, S = cfg["paths"], cfg["stratify"]
man = [r for r in csv.DictReader(open(P["manifest"]))]
sp = write_split(man, P["split_json"], train_frac=S["train_frac"],
                 val_min=S["val_min"], val_max=S["val_max"],
                 balance=S.get("balance", False),
                 sampling=S.get("sampling", "natural"))
print("split sizes:", {k: len(sp[k]) for k in ("train","val","unused")})
print(f"sampling mode: {sp['params']['sampling']}")
print(f"{'scene':<6}{'total':>10}{'train':>10}{'val':>7}{'unused':>10}")
# Display names come from the authoritative scene_name column in the manifest
# (whichever labeller wrote it), so the printed table matches train/evaluate.
# The old hardcoded {1:Metropolis,...} dict was 1-indexed and mislabelled the
# default 0-indexed learned 4-class scenes.
names = {}
for r in man:
    try:
        names[int(r["scene"])] = r.get("scene_name") or str(r["scene"])
    except (KeyError, ValueError, TypeError):
        pass
for k, v in sp["by_scene"].items():
    sid = int(k[1:]); nm = names.get(sid, k)
    print(f"{nm:<12}{v['total']:>10}{v['train']:>10}{v['val']:>7}{v['unused']:>10}")
if sp.get("train_weights"):
    print(f"[weighted] each scene drawn with equal probability "
          f"(~{100.0/len(sp['by_scene']):.1f}% of every epoch); "
          f"epoch length = {len(sp['train'])} tiles")
PY
