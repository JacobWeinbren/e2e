#!/usr/bin/env python3
"""OPTIONAL raster-quality pass: rebuild gt/depth (and prev where
prior_pts.npz exists) from the per-tile POINT ARCHIVES with an
UNCAPPED linear fill. CHANGES #58b.

Why: 13_fix's fill interpolated from a capped 8k-cell subsample for
speed, leaving visible Delaunay facets where ground data is sparse
(e.g. Metropolis, supp<=1m ~60%). The npz archives still hold the
truth, so the rasters can be regenerated exactly and filled densely.

Cost ~0.5-1.5 s/tile (4-10 h at 16 workers over ~427k tiles). Do NOT
run while a training job you intend to resume is mid-flight: changing
GT mid-run makes the metric series discontinuous. Run before the next
restart / production run. Idempotent via .refined_v2 marker.

Usage:
  python scripts/14_refine_rasters.py --root /root/uk_prep_pairs \
      --workers 16
"""
import argparse, os, traceback
import numpy as np
from concurrent.futures import ProcessPoolExecutor

PS = 0.5
TPX = 256


def binned(stat, xi, yi, val, H, W):
    flat = yi * W + xi
    cnt = np.bincount(flat, minlength=H * W).astype(np.float32)
    if stat == "mean":
        s = np.bincount(flat, weights=val, minlength=H * W)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (s / cnt).astype(np.float32)
        r[cnt == 0] = np.nan
    else:
        r = np.full(H * W, -np.inf, np.float32)
        np.maximum.at(r, flat, val.astype(np.float32))
        r[cnt == 0] = np.nan
    return r.reshape(H, W)


def fill_dense(a):
    """Uncapped linear fill + nearest at the hull."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy import ndimage
    m = np.isfinite(a)
    if m.all():
        return a.astype(np.float32)
    if not m.any():
        return np.zeros_like(a, np.float32)
    yy, xx = np.nonzero(m)
    out = LinearNDInterpolator(np.column_stack([yy, xx]), a[yy, xx])(
        np.indices(a.shape).reshape(2, -1).T).reshape(a.shape)
    out = out.astype(np.float32)
    hole = ~np.isfinite(out)
    if hole.any():
        _, (iy, ix) = ndimage.distance_transform_edt(
            ~m, return_indices=True)
        out[hole] = a[iy[hole], ix[hole]]
    return out


def refine(td):
    mark = os.path.join(td, ".refined_v2")
    if os.path.exists(mark):
        return "skip"
    try:
        pts = np.load(os.path.join(td, "pts.npz"))
        xyz, lab = pts["xyz"], pts["labels"]
        xi = np.clip((xyz[:, 0] / PS).astype(int), 0, TPX - 1)
        yi = np.clip((xyz[:, 1] / PS).astype(int), 0, TPX - 1)
        g = lab == 0
        if g.sum() >= 50:
            np.save(os.path.join(td, "gt_dem_full.npy"),
                    fill_dense(binned("mean", xi[g], yi[g],
                                      xyz[g, 2].astype(np.float32),
                                      TPX, TPX)))
        np.save(os.path.join(td, "depth_full.npy"),
                fill_dense(binned("max", xi, yi,
                                  xyz[:, 2].astype(np.float32),
                                  TPX, TPX)))
        pp = os.path.join(td, "prior_pts.npz")
        if os.path.exists(pp):
            q = np.load(pp)
            qz, ql = q["xyz"], q["labels"]
            qg = ql == 0
            if qg.sum() >= 200:
                qxi = np.clip((qz[qg, 0] / PS).astype(int), 0, TPX - 1)
                qyi = np.clip((qz[qg, 1] / PS).astype(int), 0, TPX - 1)
                np.save(os.path.join(td, "prev_dtm_full.npy"),
                        fill_dense(binned("mean", qxi, qyi,
                                          qz[qg, 2].astype(np.float32),
                                          TPX, TPX)))
        open(mark, "w").close()
        return "refined"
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
    n = {"refined": 0, "skip": 0, "error": 0}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(refine, tiles, chunksize=32)):
            n[r] += 1
            if i % 200 == 0:
                print(f"  {i}/{len(tiles)} {n}", end="\r", flush=True)
    print(f"\ndone: {n}")


if __name__ == "__main__":
    main()
