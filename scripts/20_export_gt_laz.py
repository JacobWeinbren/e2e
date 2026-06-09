#!/usr/bin/env python3
"""Export the cache GT DTM (Delaunay-linear TIN over EA class-2) as a
georeferenced LAZ point cloud, one per SCENE (CHANGES #61b).

For each cell in selection.json, every cache tile's gt_dem_full.npy
(256 px = 128 m, abutting) becomes one point per finite cell at its world
coordinate -- the world origin recovered from the parent COPC's point
minimum (same anchor as 17/18: x0 = floor(xmin/128)*128, tx0 = x0 + c*128).
Output is EPSG:27700, every point classified ground (it IS the bare-earth
surface), so you can load it beside the model's classified LAZ and read the
cliff directly. Void cells (no class-2 -> NaN) are skipped.

    python scripts/20_export_gt_laz.py \\
        --root /root/uk_prep_pairs \\
        --sel  /root/uk_raw/steepcoast/selection.json \\
        --out-dir /root/steepcoast_gt_laz
"""
import argparse
import json
import os
import re

import numpy as np

TPX = 256
PXL = 0.5
STEP_M = TPX * PXL          # 128 m tile pitch (matches 12_prep)


def parse_rc(tile_id):
    m = re.search(r"_r(\d+)c(\d+)$", tile_id)
    return (int(m.group(1)), int(m.group(2))) if m else None


def tile_origin(copc_xmin, copc_ymin, r, c, step=STEP_M):
    """World origin of tile (r,c), reproducing 12_prep's flooring."""
    x0 = np.floor(copc_xmin / step) * step
    y0 = np.floor(copc_ymin / step) * step
    return x0 + c * step, y0 + r * step


def gt_points(gt, tx0, ty0, ps=PXL):
    """Finite GT cells -> (X, Y, Z) world coords. Raster is [row=y, col=x]
    (the dataset's gy=y/px, gx=x/px convention)."""
    fin = np.isfinite(gt)
    ii, jj = np.where(fin)
    X = tx0 + (jj + 0.5) * ps
    Y = ty0 + (ii + 0.5) * ps
    Z = gt[ii, jj].astype(np.float64)
    return X, Y, Z


def copc_mins(path):
    import laspy
    with laspy.open(path) as f:
        mn = f.header.mins
    return float(mn[0]), float(mn[1])


def write_laz(path, X, Y, Z, epsg=27700):
    import laspy
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.offsets = [np.floor(X.min()), np.floor(Y.min()), np.floor(Z.min())]
    h.scales = [0.001, 0.001, 0.001]
    try:
        import pyproj
        h.add_crs(pyproj.CRS.from_epsg(epsg))
    except Exception:
        pass
    las = laspy.LasData(h)
    las.x = X
    las.y = Y
    las.z = Z
    las.classification = np.full(len(X), 2, np.uint8)   # bare-earth = ground
    las.write(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out-dir", default="/root/steepcoast_gt_laz")
    a = ap.parse_args()
    sel = json.load(open(a.sel))
    copc_of = {s["cell"]: s["copc"] for s in sel}
    cells = sorted(copc_of)
    os.makedirs(a.out_dir, exist_ok=True)
    for cell in cells:
        cpath = copc_of[cell]
        if not os.path.exists(cpath):
            print(f"  {cell}: parent COPC missing ({cpath}); skip")
            continue
        xmin, ymin = copc_mins(cpath)
        Xs, Ys, Zs = [], [], []
        ntiles = 0
        for d in sorted(os.listdir(a.root)):
            if not d.startswith(cell + "_"):
                continue
            rc = parse_rc(d)
            gp = os.path.join(a.root, d, "gt_dem_full.npy")
            if rc is None or not os.path.exists(gp):
                continue
            tx0, ty0 = tile_origin(xmin, ymin, rc[0], rc[1])
            X, Y, Z = gt_points(np.load(gp), tx0, ty0)
            if len(X):
                Xs.append(X); Ys.append(Y); Zs.append(Z)
                ntiles += 1
        if not Xs:
            print(f"  {cell}: no GT cells found; skip")
            continue
        X = np.concatenate(Xs); Y = np.concatenate(Ys); Z = np.concatenate(Zs)
        outp = os.path.join(a.out_dir, f"{cell}_gt_dtm.laz")
        write_laz(outp, X, Y, Z)
        print(f"  {cell}: {ntiles} tiles, {len(X)} GT points  EPSG:27700  -> "
              f"{os.path.basename(outp)}")
    print(f"[20] wrote scene GT-DTM LAZ to {a.out_dir}")


if __name__ == "__main__":
    main()
