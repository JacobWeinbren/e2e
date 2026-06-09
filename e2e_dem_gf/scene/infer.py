"""Apply a trained terrain-scene classifier to DEFRA preprocess tiles and
rewrite the manifest's scene column (so the stratified split then uses the
LEARNED scene rather than the heuristic).

Progress is reported with a tqdm bar (rate + ETA); if tqdm is unavailable it
falls back to periodic prints. The per-tile cost is the representation build
(scipy on CPU), so raise --workers for more throughput.

Run:
  python -m e2e_dem_gf.scene.infer --ckpt /root/runs/scene/scene_best.pt \
     --prep_root /root/uk_prep --manifest /root/uk_prep/manifest.csv \
     --out_manifest /root/uk_prep/manifest.csv
"""
from __future__ import annotations
import argparse, csv, os, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import TLFNet
from .dataset import PrepTileDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prep_root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_manifest", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int,
                    default=min((os.cpu_count() or 8), 16))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    # The learned scene classifier is OPTIONAL: it only upgrades the
    # heuristic scene labels (written at prep time) to learned ones. If no
    # checkpoint exists (03_scene_train.sh was never run), keep the
    # heuristic labels already in the manifest and skip cleanly so the
    # pipeline (stratify -> train) proceeds without a scary traceback.
    if not os.path.exists(a.ckpt):
        print(f"[scene] no scene classifier at {a.ckpt}; keeping the "
              f"heuristic scene labels already in the manifest. Run "
              f"scripts/03_scene_train.sh to train a learned classifier. "
              f"Skipping scene apply.", flush=True)
        return
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = TLFNet(in_ch=len(ck["channels"]), num_classes=ck["num_classes"],
                   n_views=ck["n_views"]).to(dev)
    model.load_state_dict(ck["model"]); model.eval()

    rows = list(csv.DictReader(open(a.manifest)))
    ids = [r["tile_id"] for r in rows
           if (Path(a.prep_root) / r["tile_id"] / "pts.npz").exists()]
    n = len(ids)
    print(f"[scene] applying classifier to {n} tiles "
          f"(batch {a.batch_size}, {a.workers} workers, device {dev})",
          flush=True)
    ds = PrepTileDataset(a.prep_root, ids, size=ck["size"], n_views=ck["n_views"])
    dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers,
                    pin_memory=True)

    try:
        from tqdm import tqdm
        bar = tqdm(total=n, unit="tile", dynamic_ncols=True, smoothing=0.1)
        use_tqdm = True
    except Exception:
        bar = None; use_tqdm = False

    pred, conf = {}, {}
    t0 = time.time(); seen = 0
    with torch.no_grad():
        for x, tids in dl:
            logit, _ = model(x.to(dev, non_blocking=True))
            p = torch.softmax(logit.float(), 1)
            c, k = p.max(1)
            for tid, ki, ci in zip(tids, k.cpu().tolist(), c.cpu().tolist()):
                pred[tid] = ki; conf[tid] = ci
            seen += len(tids)
            if use_tqdm:
                bar.update(len(tids))
            elif seen % (a.batch_size * 20) == 0 or seen == n:
                el = time.time() - t0; r = seen / max(el, 1e-9)
                print(f"[scene] {seen}/{n}  ({r:.0f} tiles/s)  "
                      f"ETA {(n-seen)/max(r,1e-9)/60:.1f} min", flush=True)
    if use_tqdm:
        bar.close()

    names = {int(kk): vv for kk, vv in ck["class_names"].items()} \
        if isinstance(ck["class_names"], dict) else dict(enumerate(ck["class_names"]))
    for r in rows:
        tid = r["tile_id"]
        if tid in pred:
            r["scene"] = pred[tid]                # learned label drives stratify
            r["scene_name"] = names.get(pred[tid], str(pred[tid]))
            r["scene_conf"] = f"{conf[tid]:.3f}"
            r["scene_source"] = "learned"
    fields = list(rows[0].keys())
    for extra in ("scene_conf", "scene_source"):
        if extra not in fields:
            fields.append(extra)
    with open(a.out_manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    # quick label histogram so you can eyeball the distribution immediately
    from collections import Counter
    hist = Counter(names.get(v, str(v)) for v in pred.values())
    el = time.time() - t0
    print(f"[scene] relabelled {len(pred)} tiles in {el/60:.1f} min "
          f"-> {a.out_manifest}", flush=True)
    print("[scene] learned scene distribution:")
    for nm, ct in hist.most_common():
        print(f"   {nm:12s}: {ct}  ({100*ct/max(len(pred),1):.1f}%)")


if __name__ == "__main__":
    main()
