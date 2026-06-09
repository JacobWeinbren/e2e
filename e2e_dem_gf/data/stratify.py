"""Scene-stratified train/val split over the nine OpenGF categories.

Requirement: train on 25% of every scene type so the model is not
dominated by abundant flat countryside; hold out 5-10 validation tiles
per type so metrics are reported at every difficulty level.

`balance=True` instead takes an EQUAL count per type (= 25%-rule still
applied as a cap) which is the strongest guard against flat-countryside
domination; the default honours the literal "25% per type".
"""
from __future__ import annotations
import json
import random
from collections import defaultdict
from pathlib import Path


def stratified_split(manifest, train_frac=0.25, val_min=5, val_max=10,
                     balance=False, seed=42, sampling="natural"):
    """manifest: list of {"tile_id":str, "scene":int(1..9), ...}.

    sampling controls how the TRAIN pool is built (val is always 5-10/scene):
      "natural"  : train_frac of EACH scene's own tiles (keeps real imbalance).
      "balanced" : hard cap every scene to train_frac of the SMALLEST scene
                   (equal counts; discards most of the common scenes).
      "weighted" : keep train_frac of EACH scene's tiles (wide coverage) AND
                   emit per-tile weights so every scene is drawn with EQUAL
                   probability per epoch.
      "weighted_full" : put ALL non-val tiles of every scene in the pool (no
                   train_frac cut -> nothing discarded) AND emit per-tile
                   weights so each scene is still drawn with EQUAL probability
                   per epoch. RECOMMENDED for many-epoch training: the model
                   eventually sees every tile, while rare scenes (Mountain) are
                   up-weighted so they appear as often as common ones.
    Returns {train, val, unused, by_scene, train_scenes[, train_weights]}."""
    rng = random.Random(seed)
    by_scene = defaultdict(list)
    for rec in manifest:
        by_scene[int(rec["scene"])].append(rec["tile_id"])

    # equal-count cap if balancing
    balance = balance or (sampling == "balanced")
    counts = {s: len(v) for s, v in by_scene.items()}
    bal_cap = min(counts.values()) if (balance and counts) else None

    train, val, unused, summary = [], [], [], {}
    train_scenes = []
    for s in sorted(by_scene):
        ids = list(by_scene[s]); rng.shuffle(ids)
        n = len(ids)
        v = max(0, min(val_max, n - 1))
        v = v if v >= val_min else min(v, n)          # small types: take <min
        val_ids = ids[:v]; rest = ids[v:]
        if sampling == "weighted_full":
            n_train = len(rest)                       # use ALL non-val tiles
        else:
            n_train = round(train_frac * n)
            if bal_cap is not None:
                n_train = min(n_train, max(1, round(train_frac * bal_cap)))
            n_train = min(n_train, len(rest))
        tr = rest[:n_train]; un = rest[n_train:]
        train += tr; val += val_ids; unused += un
        train_scenes += [s] * len(tr)
        summary[f"S{s}"] = {"total": n, "train": len(tr),
                            "val": len(val_ids), "unused": len(un)}
    out = {"train": train, "val": val, "unused": unused,
           "train_scenes": train_scenes, "by_scene": summary,
           "params": {"train_frac": train_frac, "val_min": val_min,
                      "val_max": val_max, "balance": balance,
                      "sampling": sampling}}
    if sampling in ("weighted", "weighted_full"):
        # weight_i = 1 / (K * count of tile_i's scene) -> equal mass per scene
        from collections import Counter
        cnt = Counter(train_scenes)
        K = len(cnt)
        out["train_weights"] = [1.0 / (K * cnt[sc]) for sc in train_scenes]
    return out


def write_split(manifest, out_json, **kw):
    sp = stratified_split(manifest, **kw)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(sp, indent=2))
    return sp
