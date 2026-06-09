#!/usr/bin/env python3
"""Regenerate ONLY the radiometry rasters (intensity_full.npy, returns_full.npy)
for every cached preprocess tile, using the FIXED round()-binned
surface_radiometry_rasters -- WITHOUT re-running the full preprocess.

Why this exists: the floor->round radiometry registration fix changes the
CONTENT of the two cached radiometry rasters, but nothing else in the cache.
depth_full.npy, gt_dem_full.npy, pts.npz, meta.json, the manifest and the
split are all unaffected, so a full (many-hour) re-preprocess is wasted work.
This script reproduces exactly the call preprocess.py makes per tile:

    surface_radiometry_rasters(P, I, NR, (0.0, 0.0), H, W, pixel_size,
                               median=i_med, iqr=i_iqr)

with P/I/NR loaded from the tile's pts.npz (points are stored already
translated to the tile origin, hence origin=(0,0)), H,W read from the tile's
existing depth_full.npy (guaranteed registration with the depth channel), and
the per-tile normalisation constants taken from meta.json (recomputed from the
points only if missing). Pure numpy + small file I/O -> minutes, not hours.

Writes are atomic (tmp file + os.replace), so the script is safe to interrupt
and idempotent to re-run.

Run from the repo root:
  python scripts/regen_radiometry.py --prep_root /root/uk_prep --workers 16
"""
from __future__ import annotations
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from e2e_dem_gf.data.radiometry import (surface_radiometry_rasters,   # noqa: E402
                                        intensity_stats)


def regen_tile(d_str: str) -> str:
    d = Path(d_str)
    try:
        pts = np.load(d / "pts.npz")
        P = pts["xyz"].astype(np.float64)              # already tile-local (min ~ 0)
        I = pts["intensity"].astype(np.float64)        # stored uint16 (LAS native)
        NR = pts["number_of_returns"].astype(np.int64)
        H, W = np.load(d / "depth_full.npy", mmap_mode="r").shape  # header only
        meta = {}
        mp = d / "meta.json"
        if mp.exists():
            try:
                meta = json.loads(mp.read_text())
            except Exception:
                meta = {}
        px = float(meta.get("pixel_size", 0.5))
        med, iqr = meta.get("intensity_median"), meta.get("intensity_iqr")
        if med is None or iqr is None:                 # fallback: identical recompute
            med, iqr = intensity_stats(I)
        inten, rets = surface_radiometry_rasters(P, I, NR, (0.0, 0.0), H, W, px,
                                                 median=float(med), iqr=float(iqr))
        for name, arr in (("intensity_full.npy", inten), ("returns_full.npy", rets)):
            tmp = d / (name + ".tmp.npy")              # np.save keeps .npy suffix
            np.save(tmp, arr.astype(np.float32))
            os.replace(tmp, d / name)                  # atomic on the same fs
        return ""
    except Exception as e:
        return f"{d.name}: {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep_root", required=True)
    ap.add_argument("--workers", type=int,
                    default=min((os.cpu_count() or 8), 16))
    ap.add_argument("--limit", type=int, default=0,
                    help="process only the first N tiles (smoke test)")
    a = ap.parse_args()

    root = Path(a.prep_root)
    dirs = sorted(str(p.parent) for p in root.glob("*/pts.npz"))
    if a.limit:
        dirs = dirs[: a.limit]
    n = len(dirs)
    if n == 0:
        raise SystemExit(f"no tiles found under {root} (expected <tile>/pts.npz)")
    print(f"[regen] rebuilding radiometry rasters for {n} tiles "
          f"({a.workers} workers) under {root}", flush=True)

    try:
        from tqdm import tqdm
        bar = tqdm(total=n, unit="tile", dynamic_ncols=True, smoothing=0.05)
    except Exception:
        bar = None

    fails, done, t0 = [], 0, time.time()
    with Pool(a.workers) as pool:
        for err in pool.imap_unordered(regen_tile, dirs, chunksize=64):
            done += 1
            if err:
                fails.append(err)
            if bar:
                bar.update(1)
            elif done % 2000 == 0 or done == n:
                r = done / max(time.time() - t0, 1e-9)
                print(f"[regen] {done}/{n} ({r:.0f} tiles/s, "
                      f"ETA {(n-done)/max(r,1e-9)/60:.1f} min)", flush=True)
    if bar:
        bar.close()
    el = (time.time() - t0) / 60
    print(f"[regen] done: {n - len(fails)}/{n} ok in {el:.1f} min", flush=True)
    if fails:
        print(f"[regen] {len(fails)} FAILED (first 20):", flush=True)
        for f in fails[:20]:
            print("   " + f, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
