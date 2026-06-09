"""Preprocess raw DEFRA COPC tiles into model-ready caches -- PARALLEL.

Each raw tile is split into `tile_m` sub-tiles; per sub-tile we cache
    depth_full.npy  (H,W f32, m)  upward-perspective projection (GPU)
    gt_dem_full.npy (H,W f32, m)  TIN raster of class-2 ground (CPU, scipy)
    pts.npz         xyz (tile-local m), labels (1=NG,0=GR)
    meta.json       scene id, features, counts

Speed:
  * a process pool spreads the CPU-heavy work (laspy read, GT-DEM griddata,
    scene features) across all cores;
  * the depth-map projection runs on the GPU inside each worker (the numpy
    path is far too slow for ~1 M-point tiles);
  * `--scene none` skips the heuristic features entirely (recommended when
    you relabel with the learned classifier in step 04);
  * RESUMABLE -- re-running skips tiles already done, so an interrupted run
    just continues.

Run:  python -m e2e_dem_gf.data.preprocess --raw <dir> --out <dir> --workers N
"""
from __future__ import annotations
import argparse, csv, json, os, time
from pathlib import Path
import numpy as np
from .copc_io import read_laz, clean_mask
from .tiling import tile_indices
from .gt_dtm import rasterize_ground
from .radiometry import intensity_stats, surface_radiometry_rasters
from .scene_features import compute_features
from .scene_classify import classify_scene, scene_name
from ..model.projection import ProjectionConfig, depth_map_numpy


def _project(P, cfg, gpu_chunk):
    try:
        import torch
        if torch.cuda.is_available():
            from ..model.projection import depth_map_torch
            d, ztop, org, zfloor = depth_map_torch(P, cfg, device="cuda",
                                                   point_chunk=gpu_chunk)
            out = (d.detach().cpu().numpy().astype(np.float32) + zfloor)  # -> absolute m
            del d
            torch.cuda.empty_cache()   # return cached blocks to the driver
            return out, float(ztop + zfloor), org
    except Exception:
        pass
    dd, zt, og, zfl = depth_map_numpy(P, cfg)
    return dd + zfl, float(zt + zfl), og   # absolute metres


def preprocess_file(path, out_root, cfg, tile_m=500.0, max_points=3_000_000,
                    min_points=20000, gpu_chunk=64000, do_scene=True,
                    ground_classes=(2, 9), drop_noise=False, drop_withheld=False,
                    drop_overlap=False, gt_dtm_dir=None, gt_decimate=False):
    from .gt_dtm import sample_external_dtm
    xyz, cls, flags, rad = read_laz(path, with_flags=True, with_radiometry=True)
    if cls is None:
        cls = np.zeros(len(xyz), np.uint8)
    intensity = rad["intensity"]; nret = rad["number_of_returns"]
    # DEFRA-specific cleaning: by default a no-op (noise kept; see clean_mask).
    keep = clean_mask(cls, flags, drop_noise=drop_noise,
                      drop_withheld=drop_withheld, drop_overlap=drop_overlap)
    if not keep.all():
        xyz, cls = xyz[keep], cls[keep]
        intensity, nret = intensity[keep], nret[keep]
    n_sub = 0
    for t in tile_indices(xyz[:, :2], tile_size=tile_m, overlap=0.0,
                          min_points=min_points):
        m = t["mask"]
        P = xyz[m].copy(); C = cls[m]
        I = intensity[m]; NR = nret[m]
        world_origin = (float(P[:, 0].min()), float(P[:, 1].min()))   # EPSG:27700
        P[:, 0] -= world_origin[0]; P[:, 1] -= world_origin[1]
        if len(P) > max_points:
            sel = np.random.choice(len(P), max_points, replace=False)
            P, C, I, NR = P[sel], C[sel], I[sel], NR[sel]
        depth, ztop, _ = _project(P, cfg, gpu_chunk)
        H, W = depth.shape
        gmask = np.isin(C, np.asarray(ground_classes))
        ground = P[gmask] if gmask.any() else P
        if gt_dtm_dir:
            # Preferred GT: sample the EA bare-earth DTM (NLP/Composite) GeoTIFFs
            # at this tile's world coordinates -- a QC'd surface, not a re-TIN of
            # the vendor's class-2 autoclassification (which is circular).
            gt_dem = sample_external_dtm(gt_dtm_dir, world_origin,
                                         cfg.pixel_size, H, W)
            if gt_dem is None:                       # no DTM coverage -> fall back
                gt_dem, _ = rasterize_ground(ground, np.array([0.0, 0.0]),
                                             cfg.pixel_size, H, W,
                                             decimate=gt_decimate)
        else:
            gt_dem, _ = rasterize_ground(ground, np.array([0.0, 0.0]),
                                         cfg.pixel_size, H, W,
                                         decimate=gt_decimate)
        if do_scene:
            feats = compute_features(P, C, np.array([0.0, 0.0]),
                                     cfg.pixel_size, H, W, dtm=gt_dem)
            scene = classify_scene(feats); sname = scene_name(scene)
        else:
            # placeholder only: step 04 (scene/infer) overwrites both fields with
            # the learned class + its 0-indexed name. "unclassified" makes a
            # skipped step 04 obvious instead of silently mislabelling tiles.
            feats = {"n_points": int(len(P))}; scene = 0; sname = "unclassified"
        labels = (~gmask).astype(np.int8)          # 1=non-ground, 0=ground(incl. water)
        tid = f"{Path(path).stem}__r{t['row']}c{t['col']}"
        d = Path(out_root) / tid; d.mkdir(parents=True, exist_ok=True)
        np.save(d / "depth_full.npy", depth)
        g = np.full(depth.shape, np.nan, np.float32)
        gh = min(gt_dem.shape[0], depth.shape[0]); gw = min(gt_dem.shape[1], depth.shape[1])
        g[:gh, :gw] = gt_dem[:gh, :gw]
        np.save(d / "gt_dem_full.npy", g)
        # radiometry RASTERS -> extra generator input channels (intensity +
        # multi-return fraction), aligned to the depth grid. The bare-earth
        # surface can then depend on radiometry (rock vs vegetation). Intensity
        # is robustly, gain-invariantly normalised per tile.
        i_med, i_iqr = intensity_stats(I)
        inten_r, rets_r = surface_radiometry_rasters(
            P, I, NR, (0.0, 0.0), H, W, cfg.pixel_size, median=i_med, iqr=i_iqr)
        np.save(d / "intensity_full.npy", inten_r)
        np.save(d / "returns_full.npy", rets_r)
        # pts.npz: points + ground labels (threshold supervision) AND per-point
        # intensity + return count. The rasters above feed TRAINING (pre-aligned
        # to the depth grid); inference re-tiles the scene on its own grid, so it
        # rebuilds the radiometry channels from these per-point arrays.
        np.savez_compressed(d / "pts.npz", xyz=P.astype(np.float32), labels=labels,
                            intensity=I.astype(np.uint16),
                            number_of_returns=NR.astype(np.uint8))
        meta = {"tile_id": tid, "scene": scene, "scene_name": sname,
                "src": str(path), "world_origin_xy": world_origin,
                "crs": "EPSG:27700", "pixel_size": cfg.pixel_size,
                "intensity_median": i_med, "intensity_iqr": i_iqr, **feats}
        (d / "meta.json").write_text(json.dumps(meta))
        n_sub += 1
    return Path(path).stem, n_sub


def _worker(args):
    path, out_root, cfg, tile_m, gpu_chunk, do_scene, gclasses, clean, gt_dtm_dir, gt_decimate = args
    dn, dw, do = clean
    try:
        return preprocess_file(path, out_root, cfg, tile_m=tile_m,
                               gpu_chunk=gpu_chunk, do_scene=do_scene,
                               ground_classes=gclasses, drop_noise=dn,
                               drop_withheld=dw, drop_overlap=do,
                               gt_dtm_dir=gt_dtm_dir, gt_decimate=gt_decimate), None
    except Exception as e:
        return (Path(path).stem, 0), f"{type(e).__name__}: {e}"


def _build_manifest(prep, manifest):
    keys = ["tile_id", "scene", "scene_name", "n_points", "slope_med_deg",
            "build_frac", "veg_frac", "ground_frac", "build_max_area_m2"]
    rows = []
    for d in sorted(Path(prep).iterdir()):
        mj = d / "meta.json"
        if d.is_dir() and mj.exists():
            try:
                rows.append(json.loads(mj.read_text()))
            except Exception:
                pass
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    return len(rows)


def select_pending(raw, prep, done_dir):
    """Decide which raw tiles still need processing, and clean up any output
    left by a tile that was interrupted mid-processing.

    A `.done/<stem>` marker is the authoritative "this tile fully finished"
    signal (written only after the main process sees the worker return). On
    resume:
      * tiles WITH a marker are skipped;
      * tiles with sub-tile dirs but NO marker were in flight at the crash --
        their partial output is removed and they are reprocessed cleanly.
    Returns the sorted list of raw-tile Paths still to do.
    """
    import shutil
    done = {m.name for m in Path(done_dir).iterdir()} if Path(done_dir).exists() else set()
    by_stem = {}
    for d in Path(prep).iterdir():
        if d.is_dir() and "__r" in d.name:
            by_stem.setdefault(d.name.split("__r")[0], []).append(d)
    for stem, dirs in by_stem.items():
        if stem not in done:                       # interrupted mid-tile -> redo
            for d in dirs:
                shutil.rmtree(d, ignore_errors=True)
    allfiles = sorted(Path(raw).glob("*.laz")) + sorted(Path(raw).glob("*.las"))
    pending = [f for f in allfiles if f.stem not in done]
    return allfiles, pending


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--pixel_size", type=float, default=0.5)
    ap.add_argument("--rho", type=float, default=10.0)
    ap.add_argument("--tile_m", type=float, default=500.0)
    ap.add_argument("--workers", type=int, default=min((os.cpu_count() or 4), 12))
    ap.add_argument("--gpu_chunk", type=int, default=96000,
                    help="points/chunk for the GPU projection splat. Peak GPU "
                         "mem ~ workers * gpu_chunk * (2*3*rho+1)^2 * ~24 B. The "
                         "default exact splat processes EVERY point, so lower this "
                         "(or --workers) if you hit CUDA OOM; --fast_projection "
                         "splats far fewer points.")
    ap.add_argument("--scene", choices=["heuristic", "none"], default="heuristic")
    ap.add_argument("--ground_classes", default="2,9",
                    help="ASPRS classes treated as ground (default 2,9 = ground+water)")
    ap.add_argument("--drop_noise", action="store_true",
                    help="drop ASPRS noise classes 7/18 before projection. "
                         "DEFAULT: keep them -- noise stays in the cloud and the "
                         "ground-filter labels it non-ground via |z-DEM|<theta.")
    ap.add_argument("--drop_withheld", action="store_true",
                    help="drop withheld-flagged points (default: keep)")
    ap.add_argument("--drop_overlap", action="store_true",
                    help="drop overlap-flagged points (default: keep)")
    ap.add_argument("--gt_dtm_dir", default=None,
                    help="directory of EA bare-earth DTM GeoTIFFs (NLP/Composite). "
                         "If given, GT DEMs are SAMPLED from these (preferred) "
                         "instead of re-TIN-ing the vendor's class-2 points.")
    ap.add_argument("--decimate_gt", action="store_true",
                    help="SPEED (opt-in): reduce ground returns to one per-cell "
                         "MEDIAN node before the TIN. ~cm-level approximation. "
                         "DEFAULT is the exact full-resolution class-2 TIN, as in "
                         "the paper (Sec. IV-B: 'TIN interpolation').")
    ap.add_argument("--fast_projection", action="store_true",
                    help="SPEED (opt-in): pre-reduce the depth-map splat to one "
                         "lowest point per cell (corr>0.9999 vs exact). DEFAULT is "
                         "the exact per-point Gaussian splat of Eq. (1).")
    ap.add_argument("--clean", action="store_true",
                    help="delete existing sub-tile caches + manifest before running "
                         "(safe; avoids shell glob limits when re-preprocessing)")
    a = ap.parse_args()
    # one BLAS thread per worker so N processes don't oversubscribe the cores
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(v, "1")
    cfg = ProjectionConfig(pixel_size=a.pixel_size, rho=a.rho)
    cfg.cell_reduce = a.fast_projection           # default False -> exact Eq.(1) splat
    gt_decimate = a.decimate_gt                   # default False -> exact full TIN
    prep = Path(a.out); prep.mkdir(parents=True, exist_ok=True)
    if a.clean:
        import shutil
        removed = 0
        for d in prep.iterdir():
            if d.is_dir() and "__r" in d.name:
                shutil.rmtree(d, ignore_errors=True); removed += 1
        shutil.rmtree(prep / ".done", ignore_errors=True)
        (prep / "manifest.csv").unlink(missing_ok=True)
        print(f"[prep] --clean: removed {removed} existing sub-tile dirs + markers",
              flush=True)
    done_dir = prep / ".done"; done_dir.mkdir(exist_ok=True)
    manifest = Path(a.manifest or (prep / "manifest.csv"))

    # resume: .done markers are authoritative; partial (interrupted) tiles are
    # cleaned and reprocessed so no tile is left with missing sub-tiles.
    allfiles, files = select_pending(a.raw, prep, done_dir)
    do_scene = (a.scene == "heuristic")
    print(f"[prep] {len(allfiles)} tiles total; {len(allfiles)-len(files)} already "
          f"done; {len(files)} to process; {a.workers} workers; scene={a.scene}",
          flush=True)

    if files:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        ctx = mp.get_context("spawn")
        t0 = time.time(); n_sub = 0; nfail = 0
        gclasses = tuple(int(x) for x in str(a.ground_classes).split(","))
        clean = (a.drop_noise, a.drop_withheld, a.drop_overlap)
        args = [(str(f), str(prep), cfg, a.tile_m, a.gpu_chunk, do_scene, gclasses,
                 clean, a.gt_dtm_dir, gt_decimate)
                for f in files]
        try:
            from tqdm import tqdm
            _bar = tqdm(total=len(files), desc="preprocessing", unit="file",
                        dynamic_ncols=True)
        except Exception:
            _bar = None
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker, ar) for ar in args]
            for n, fut in enumerate(as_completed(futs), 1):
                (stem, ns), err = fut.result()
                (done_dir / stem).touch()
                if err:
                    nfail += 1; print(f"[prep] FAIL {stem}: {err}", flush=True)
                else:
                    n_sub += ns
                if _bar is not None:
                    _bar.update(1)
                    _bar.set_postfix(sub_tiles=n_sub, fail=nfail, refresh=False)
                elif n % 50 == 0 or n == len(files):
                    el = time.time() - t0; rate = n / max(el, 1e-9)
                    eta = (len(files) - n) / max(rate, 1e-9)
                    print(f"[prep] {n}/{len(files)} files  ({rate*60:.0f}/min)  "
                          f"{n_sub} sub-tiles  fail={nfail}  ETA {eta/60:.0f} min",
                          flush=True)
        if _bar is not None:
            _bar.close()

    n = _build_manifest(prep, manifest)
    print(f"[prep] manifest: {manifest}  ({n} sub-tiles total)", flush=True)


if __name__ == "__main__":
    main()
