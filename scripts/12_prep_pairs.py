#!/usr/bin/env python3
"""Prepare epoch-PAIR training tiles from downloaded EA COPC. CHANGES #57.

For every (prior_year, curr_year) cell pair in pairs_manifest.csv:
  - CURRENT epoch -> the standard tile cache schema this repo trains on
    (depth_full/gt_dem_full/intensity_full/returns_full + pts.npz with
    labels 0=ground from the EA point classification, class 2)
  - PRIOR epoch  -> prev_dtm_full.npy (terrain raster from its classified
    ground points; absent when the subtile has too little prior coverage,
    which exercises the model's has-prior sentinel) and prior_pts.npz
    (subsampled classified prior points, stored for a future
    cross-attention / ME-CPT-style upgrade without re-downloading)
Writes manifest.csv (tile_id, scene, scene_name) with a PLACEHOLDER
relief/ground-fraction scene heuristic. The authoritative scenes and
the stratified split come from the existing pipeline stages run next:
  bash scripts/04_scene_apply.sh configs/defra_temporal.yaml
      (learned 4-class scene model, scene_model.ckpt -> rewrites
       manifest scene/scene_name in place)
  bash scripts/05_stratify.sh configs/defra_temporal.yaml
      (writes split.json with train/val/train_scenes/train_weights ->
       the 25/25/25/25 weighted sampler engages)
--delete-raw removes a pair's two .laz files once its tiles are safely
written, so the raw download footprint shrinks as prep proceeds.

Usage:
  pip install "laspy[lazrs]"
  python scripts/12_prep_pairs.py \
      --pairs /root/uk_raw/pairs_manifest.csv \
      --out /root/uk_prep_pairs [--workers 8] [--max-pairs 0] \
      [--delete-raw]
"""
import argparse, csv, os, sys, traceback
import numpy as np
from e2e_dem_gf.data.gt_dtm import sample_external_dtm
from concurrent.futures import ProcessPoolExecutor

PS = 0.5            # m / pixel


def fill_raster(a, cap=40000):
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

TPX = 256           # tile size in pixels (128 m)
NOISE = {7, 18}     # ASPRS noise classes -- dropped
GROUND = 2


def binned(stat, xi, yi, val, H, W):
    """Per-cell mean ('mean') or max ('max') raster; NaN where empty."""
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


def load_las(path):
    import laspy
    f = laspy.read(path)
    cls = np.asarray(f.classification)
    keep = ~np.isin(cls, list(NOISE))
    return (np.asarray(f.x)[keep], np.asarray(f.y)[keep],
            np.asarray(f.z)[keep], cls[keep],
            np.asarray(f.intensity)[keep].astype(np.float32),
            np.asarray(f.number_of_returns)[keep].astype(np.float32))


def scene_for(depth, gfrac):
    relief = float(np.nanpercentile(depth, 98)
                   - np.nanpercentile(depth, 2))
    if relief > 60:
        return 1, "Mountain"
    if gfrac < 0.45:
        return 0, "Metropolis"
    if gfrac < 0.62:
        return 2, "Small City"
    return 3, "Village"


def prep_pair(row, out, delete_raw=False, gt_dtm_dir=None,
              gt_dtm_root=None, require_ext_dtm=False):
    px, py, pz, pc, pi, pn = load_las(row["curr_path"])
    if len(px) < 50000:
        return []
    try:
        qx, qy, qz, qc, qi, qn = load_las(row["prior_path"])
    except Exception:
        qx = qy = qz = qc = qi = qn = np.zeros(0)
    x0 = np.floor(px.min() / (TPX * PS)) * (TPX * PS)
    y0 = np.floor(py.min() / (TPX * PS)) * (TPX * PS)
    rows = []
    nr = int(np.ceil((py.max() - y0) / (TPX * PS)))
    nc = int(np.ceil((px.max() - x0) / (TPX * PS)))
    for r in range(nr):
        for c in range(nc):
            tx0 = x0 + c * TPX * PS; ty0 = y0 + r * TPX * PS
            m = ((px >= tx0) & (px < tx0 + TPX * PS)
                 & (py >= ty0) & (py < ty0 + TPX * PS))
            if m.sum() < 8000:
                continue
            # point xy in LOCAL METRES (the dataset divides by
            # pixel_size itself: gx = x/px). Storing pixels here was
            # the unit bug that displaced every point by 2x. CHANGES #58.
            xs = (px[m] - tx0).astype(np.float32)
            ys = (py[m] - ty0).astype(np.float32)
            zs = pz[m].astype(np.float32)
            g = (pc[m] == GROUND)
            if g.mean() < 0.01 or g.mean() > 0.99:
                continue
            xi = np.clip((xs / PS).astype(int), 0, TPX - 1)
            yi = np.clip((ys / PS).astype(int), 0, TPX - 1)
            depth = binned("max", xi, yi, zs, TPX, TPX)
            _cdir = (os.path.join(gt_dtm_root,
                                  str(row["curr_year"]), "dtm")
                     if gt_dtm_root else gt_dtm_dir)
            if _cdir:
                _ext = sample_external_dtm(_cdir, (tx0, ty0),
                                           PS, TPX, TPX)
                if _ext is not None:
                    gtd = _ext
                elif require_ext_dtm:
                    continue          # no EA DTM here: skip, do not
                                      # fall back to the class-2 ramp
                else:
                    gtd = binned("mean", xi[g], yi[g], zs[g], TPX, TPX)
            elif require_ext_dtm:
                continue
            else:
                gtd = binned("mean", xi[g], yi[g], zs[g], TPX, TPX)
            inten = binned("mean", xi, yi, pi[m], TPX, TPX)
            rets = binned("mean", xi, yi, pn[m], TPX, TPX)
            tid = (f"{row['cell']}_{row['prior_year']}"
                   f"_{row['curr_year']}_r{r}c{c}")
            d = os.path.join(out, tid); os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, "depth_full.npy"),
                    fill_raster(depth))
            np.save(os.path.join(d, "gt_dem_full.npy"),
                    fill_raster(gtd))
            np.save(os.path.join(d, "intensity_full.npy"),
                    np.nan_to_num(inten))
            np.save(os.path.join(d, "returns_full.npy"),
                    np.nan_to_num(rets, nan=1.0))
            sel = np.arange(int(m.sum()))
            if len(sel) > 200000:
                sel = np.random.default_rng(0).choice(
                    len(sel), 200000, replace=False)
            np.savez(os.path.join(d, "pts.npz"),
                     xyz=np.column_stack([xs[sel], ys[sel], zs[sel]]),
                     labels=np.where(g[sel], 0, 1).astype(np.int64),
                     intensity=pi[m][sel],
                     number_of_returns=pn[m][sel].astype(np.int64))
            # prior-year EA DTM as the temporal prior (preferred over
            # prior class-2, which is unreliable); falls back below.
            _prev_ext = None
            if gt_dtm_root:
                _pdir = os.path.join(gt_dtm_root,
                                     str(row["prior_year"]), "dtm")
                _prev_ext = sample_external_dtm(_pdir, (tx0, ty0),
                                                PS, TPX, TPX)
                if _prev_ext is not None:
                    np.save(os.path.join(d, "prev_dtm_full.npy"),
                            fill_raster(_prev_ext))
            qm = ((qx >= tx0) & (qx < tx0 + TPX * PS)
                  & (qy >= ty0) & (qy < ty0 + TPX * PS)) \
                if len(qx) else np.zeros(0, bool)
            if qm.sum() >= 1000:
                qg = (qc[qm] == GROUND)
                if qg.sum() >= 500 and _prev_ext is None:
                    qxi = np.clip(((qx[qm] - tx0) / PS).astype(int),
                                  0, TPX - 1)
                    qyi = np.clip(((qy[qm] - ty0) / PS).astype(int),
                                  0, TPX - 1)
                    np.save(os.path.join(d, "prev_dtm_full.npy"),
                            fill_raster(
                                binned("mean", qxi[qg], qyi[qg],
                                       qz[qm][qg].astype(np.float32),
                                       TPX, TPX)))
                qsel = np.arange(int(qm.sum()))
                if len(qsel) > 40000:
                    qsel = np.random.default_rng(0).choice(
                        len(qsel), 40000, replace=False)
                np.savez(os.path.join(d, "prior_pts.npz"),
                         xyz=np.column_stack(
                             [(qx[qm] - tx0)[qsel],
                              (qy[qm] - ty0)[qsel],
                              qz[qm][qsel]]).astype(np.float32),
                         labels=np.where(qg[qsel], 0,
                                         1).astype(np.int64),
                         intensity=qi[qm][qsel],
                         number_of_returns=qn[qm][qsel]
                         .astype(np.int64))
            sc, sn = scene_for(depth, float(g.mean()))
            rows.append((tid, sc, sn, row["cell"]))
    if delete_raw:
        for k in ("prior_path", "curr_path"):
            try:
                os.remove(row[k])
            except OSError:
                pass
    return rows


def _one(args):
    row, out, drm, gtd, gtroot, req = args
    try:
        return prep_pair(row, out, delete_raw=drm,
                         gt_dtm_dir=gtd, gt_dtm_root=gtroot,
                         require_ext_dtm=req)
    except Exception:
        traceback.print_exc()
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--delete-raw", action="store_true",
                    help="remove the two raw .laz files of a pair once its tiles are written")
    ap.add_argument("--gt-dtm-dir", default=None,
                    help="dir of EA DTM GeoTIFFs (EPSG:27700);"
                         " GT = sampled EA bare-earth instead of"
                         " a TIN over EA class-2")
    ap.add_argument("--gt-dtm-root", default=None,
                    help="root of PER-YEAR EA DTM dirs "
                         "(<root>/<year>/dtm); curr-year DTM = GT,"
                         " prior-year DTM = temporal prior")
    ap.add_argument("--require-ext-dtm", action="store_true",
                    help="skip any tile that has no EA DTM coverage "
                         "instead of falling back to the class-2 TIN "
                         "(use after a partial/timeout-bounded fetch so "
                         "training uses only real EA bare-earth)")
    a = ap.parse_args()
    if a.gt_dtm_root or a.gt_dtm_dir:
        from e2e_dem_gf.data.gt_dtm import rasterio_available
        if not rasterio_available():
            msg = ("[12] rasterio is NOT installed, so EA DTM GeoTIFFs "
                   "cannot be sampled. Install it here:  pip install rasterio")
            if a.require_ext_dtm:
                sys.exit(msg + "\n[12] --require-ext-dtm set: aborting "
                         "(every tile would be skipped, giving 0 tiles).")
            print(msg + "\n[12] WARNING: continuing with the class-2 TIN GT "
                  "(the unreliable ramp) for ALL tiles.", file=sys.stderr)
    os.makedirs(a.out, exist_ok=True)
    pairs = list(csv.DictReader(open(a.pairs)))
    if a.max_pairs:
        pairs = pairs[: a.max_pairs]
    allrows, done = [], 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for rs in ex.map(_one, [(p, a.out, a.delete_raw, a.gt_dtm_dir,
                                 a.gt_dtm_root, a.require_ext_dtm)
         for p in pairs]):
            allrows += rs; done += 1
            print(f"  pair {done}/{len(pairs)}  tiles={len(allrows)}",
                  end="\r", flush=True)
    print()
    with open(os.path.join(a.out, "manifest.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile_id", "scene", "scene_name"])
        for tid, sc, sn, _ in allrows:
            w.writerow([tid, sc, sn])
    print(f"{len(allrows)} tiles -> {a.out}")
    print("[12] next: bash scripts/04_scene_apply.sh"
          " configs/defra_temporal.yaml")
    print("[12] then: bash scripts/05_stratify.sh"
          " configs/defra_temporal.yaml   (writes split.json)")


if __name__ == "__main__":
    main()
