#!/usr/bin/env python3
"""Repair /root/uk_prep_pairs IN PLACE -- no re-download. CHANGES #58.

Two defects from the original 12_prep are corrected per tile:
  1. UNIT BUG: pts.npz / prior_pts.npz stored x,y in PIXELS; the
     dataset expects LOCAL METRES (it divides by pixel_size itself).
     Every point was displaced ~2x across the tile -- error grows with
     relief, which is why Village looked fine and Mountain was off by
     tens of metres, and why the conditioner's reconstruction was flat
     (pillar-encoded points stretched 2x against rasters at true
     coordinates). Repair: xyz[:, :2] *= 0.5, detected by coordinate
     range so it is safe to re-run.
  2. RASTER VOIDS: gt/depth/prev rasters kept NaN holes; the pipeline
     was designed around dense (TIN-filled) GT plus a point-support
     mask that excludes fabricated cells from loss/RMSE. Repair:
     linear+nearest dense fill.
A .fixed_v1 marker makes the script idempotent and resumable.

Usage:
  python scripts/13_fix_cache.py --root /root/uk_prep_pairs --workers 16
"""
import argparse, os, sys, traceback
import numpy as np
from concurrent.futures import ProcessPoolExecutor

PS = 0.5
TPX = 256


def fill_raster(a, cap=8000):
    """Dense-fill NaN voids: linear interpolation from (subsampled)
    valid cells, nearest fallback outside the hull. Restores the dense
    external-TIN GT density the pipeline's point-support coverage mask
    (occ/gt_dist) was designed around -- fabricated cells are excluded
    from loss and RMSE by that mask, exactly as with the original TIN.
    """
    import numpy as _np
    from scipy.interpolate import LinearNDInterpolator as _LI
    from scipy import ndimage as _ndi
    m = _np.isfinite(a)
    if m.all():
        return a.astype(_np.float32)
    if not m.any():
        return _np.zeros_like(a, _np.float32)
    yy, xx = _np.nonzero(m)
    if len(yy) > cap:
        k = _np.random.default_rng(0).choice(len(yy), cap, replace=False)
        yy, xx = yy[k], xx[k]
    out = _LI(_np.column_stack([yy, xx]), a[yy, xx])(
        _np.indices(a.shape).reshape(2, -1).T).reshape(a.shape)
    out = out.astype(_np.float32)
    hole = ~_np.isfinite(out)
    if hole.any():
        _, (iy, ix) = _ndi.distance_transform_edt(~m,
                                                  return_indices=True)
        out[hole] = a[iy[hole], ix[hole]]
    return out


def fix_tile(td):
    mark = os.path.join(td, ".fixed_v1")
    if os.path.exists(mark):
        return "skip"
    try:
        for nm in ("pts.npz", "prior_pts.npz"):
            p = os.path.join(td, nm)
            if not os.path.exists(p):
                continue
            z = dict(np.load(p))
            xy = z["xyz"][:, :2]
            if xy.max() > TPX * PS * 1.01:      # pixel-unit signature
                z["xyz"] = z["xyz"].copy()
                z["xyz"][:, :2] = xy * PS
                np.savez(p, **z)
        for nm in ("gt_dem_full.npy", "depth_full.npy",
                   "prev_dtm_full.npy"):
            p = os.path.join(td, nm)
            if not os.path.exists(p):
                continue
            a = np.load(p)
            if np.isnan(a).any():
                np.save(p, fill_raster(a))
        open(mark, "w").close()
        return "fixed"
    except Exception:
        traceback.print_exc()
        return "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tiles = [os.path.join(a.root, d) for d in sorted(os.listdir(a.root))
             if os.path.isdir(os.path.join(a.root, d))]
    print(f"{len(tiles)} tile dirs")
    n = {"fixed": 0, "skip": 0, "error": 0}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(fix_tile, tiles, chunksize=64)):
            n[r] += 1
            if i % 500 == 0:
                print(f"  {i}/{len(tiles)} {n}", end="\r", flush=True)
    print(f"\ndone: {n}")


if __name__ == "__main__":
    main()
