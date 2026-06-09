"""Train the terrain-scene classifier on OpenGF, then it can be applied to
DEFRA tiles (scene/infer.py). Reports OA, per-class accuracy, Cohen's kappa,
and the confusion matrix on a held-out split.

Run:
  python -m e2e_dem_gf.scene.train --opengf_dir /data/opengf/train \
     --labels_csv /data/opengf/scene_labels.csv --num_classes 4 \
     --out /data/runs/scene --cache /data/opengf/repr_cache
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import TLFNet
from .dataset import OpenGFSceneDataset
from .labels import (load_label_csv, discover_from_layout, class_names,
                     discover_from_prime_folders, prime_of_path)
from .representation import CHANNELS


def _gc(v):
    return tuple(int(x) for x in str(v).split(",")) if isinstance(v, str) else (int(v),)


def _split(items, val_frac=0.15, seed=0):
    by = {}
    for it in items:
        by.setdefault(it[1], []).append(it)
    rng = random.Random(seed); tr, va = [], []
    for c, lst in by.items():
        rng.shuffle(lst); k = max(1, int(len(lst) * val_frac))
        va += lst[:k]; tr += lst[k:]
    return tr, va


def _confusion(y, p, K):
    m = np.zeros((K, K), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def _kappa(cm):
    n = cm.sum(); po = np.trace(cm) / n
    pe = (cm.sum(0) @ cm.sum(1)) / (n * n)
    return (po - pe) / (1 - pe + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opengf_dir", required=True)
    ap.add_argument("--labels_csv", default=None)
    ap.add_argument("--label_source", default="prime_folders",
                    choices=["prime_folders", "csv", "token"],
                    help="prime_folders: Metropolis/SmallCity/Village/"
                         "Mountain sub-folder = label (4 classes)")
    ap.add_argument("--ground_class", default="2,9",
                    help="ASPRS ground classes (default 2,9 = ground+water)")
    ap.add_argument("--num_classes", type=int, default=4, choices=[4, 9])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--n_views", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()

    exts = ("*.laz", "*.las", "*.txt", "*.xyz", "*.csv", "*.pts")
    files = sorted(f for e in exts for f in Path(a.opengf_dir).rglob(e))
    if a.label_source == "prime_folders":
        if a.num_classes != 4:
            print("[scene] prime-folder layout has 4 classes; forcing num_classes=4")
        K = 4
        items = [(str(f), c) for f in files if (c := prime_of_path(f))]
        if not items:
            raise SystemExit("No tiles under Metropolis/SmallCity/Village/"
                             "Mountain sub-folders. Did the OpenGF download run?")
    else:
        K = a.num_classes
        labels = (load_label_csv(a.labels_csv, K) if a.label_source == "csv"
                  else discover_from_layout(a.opengf_dir, K))
        items = [(str(f), labels[f.stem]) for f in files if f.stem in labels]
        if not items:
            raise SystemExit("No labelled tiles found (label_source="
                             f"{a.label_source}).")
    raw_names = class_names(K)
    # CrossEntropy needs targets in [0, K); our labels are 1-based (prime 1-4,
    # sub 1-9) so remap whatever classes are actually present to 0..K-1.
    present = sorted({lab for _, lab in items})
    remap = {c: i for i, c in enumerate(present)}
    items = [(pth, remap[lab]) for pth, lab in items]
    K = len(present)
    names = {i: raw_names.get(c, str(c)) for c, i in remap.items()}
    tr, va = _split(items)
    print(f"[scene] {len(items)} labelled tiles  ({len(tr)} train / {len(va)} val), "
          f"{K} classes -> {names}, channels={CHANNELS}")

    dev = a.device
    dl_tr = DataLoader(OpenGFSceneDataset(tr, a.size, a.n_views, a.cache, True, _gc(a.ground_class)),
                       batch_size=a.batch_size, shuffle=True,
                       num_workers=a.workers, pin_memory=True, drop_last=True)
    dl_va = DataLoader(OpenGFSceneDataset(va, a.size, a.n_views, a.cache, False, _gc(a.ground_class)),
                       batch_size=a.batch_size, num_workers=a.workers,
                       pin_memory=True)

    model = TLFNet(in_ch=len(CHANNELS), num_classes=K, n_views=a.n_views).to(dev)
    fwd = torch.compile(model) if a.compile else model
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    ce = torch.nn.CrossEntropyLoss()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for ep in range(a.epochs):
        model.train()
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.split(":")[0], dtype=torch.bfloat16):
                logit, _ = fwd(x)
                loss = ce(logit.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
        # validation
        model.eval(); ys, ps = [], []
        with torch.no_grad():
            for x, y in dl_va:
                logit, _ = fwd(x.to(dev))
                ps += logit.argmax(1).cpu().tolist(); ys += y.tolist()
        cm = _confusion(np.array(ys), np.array(ps), K)
        oa = 100.0 * np.trace(cm) / max(cm.sum(), 1)
        kap = _kappa(cm)
        pc = 100.0 * np.diag(cm) / np.clip(cm.sum(1), 1, None)
        print(f"[ep {ep+1}/{a.epochs}] val OA={oa:.2f}  kappa={kap:.3f}  "
              f"per-class={np.round(pc,1).tolist()}", flush=True)
        if oa > best:
            best = oa
            torch.save({"model": model.state_dict(), "num_classes": K,
                        "n_views": a.n_views, "size": a.size,
                        "channels": CHANNELS, "class_names": names,
                        "val_OA": float(oa), "val_kappa": float(kap)},
                       out / "scene_best.pt")
    print(f"[scene] best val OA={best:.2f}; confusion:\n{cm}")
    (out / "classes.json").write_text(json.dumps(
        {"num_classes": K, "class_names": {int(k): v for k, v in names.items()}}, indent=2))


if __name__ == "__main__":
    main()
