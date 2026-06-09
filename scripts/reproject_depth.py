"""Rebuild depth_full.npy IN PLACE from the cached pts.npz, using the corrected
upward projection (row=y / col=x).

Why this exists
---------------
The projection-orientation fix changed only how the depth map is rasterised;
it did NOT change the points (pts.npz) or the GT DEM (gt_dem_full.npy, which
was always written with the correct row=y/col=x convention). So if you have an
existing preprocessed tree, you do not need the full preprocess pipeline to
pick up the fix -- you only need to recompute the depth maps from the points
already on disk. That skips LAZ reading, GT TIN rasterisation and scene-feature
computation. Scene classification reads the POINTS (pts.npz) and the GT DEM,
never the depth map, so tile scene labels / the manifest / the split are
unaffected and do NOT need rebuilding.

This pass also satisfies the "keep noise" policy automatically: the depth map
is rebuilt from whatever points are in pts.npz, so if those were written
WITHOUT noise dropping (the default, and what the original run produced) the
rebuilt depth includes the noise returns -- exactly as intended.

When you must NOT use this
--------------------------
If your pts.npz was written WITH --drop_noise / --drop_withheld and you now
want those returns kept, the points are gone from the cache and a fast
reproject cannot bring them back -- re-run preprocess from the raw LAZ instead.

Speed / parallelism
-------------------
The projection runs on the GPU. --workers N runs N processes that share the
one GPU; because each tile is largely I/O + short kernels, several processes
overlap well and give a solid (sub-linear) speed-up. --resume writes a
``.reproj_done`` marker per tile and skips finished tiles, so an interrupted
rebuild can be restarted without redoing work.

Usage
-----
  # verify first (writes nothing): confirms the OLD cache was the transpose
  python scripts/reproject_depth.py --config configs/defra.yaml \
         --prep /root/uk_prep --check

  # rebuild in place, parallel + restartable
  python scripts/reproject_depth.py --config configs/defra.yaml \
         --prep /root/uk_prep --workers 6 --resume
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root on path

import numpy as np
import yaml

from e2e_dem_gf.model.projection import ProjectionConfig
from e2e_dem_gf.data.preprocess import _project

MARKER = ".reproj_done"


def _corr(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    if a.size != b.size or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _work(task):
    """Process ONE tile. task = (pts_path, pixel_size, rho, gpu_chunk, check,
    resume). Returns (status, name, payload) where status is one of
    ok/skip/cmp/shape/noold/fail. Module-level so it is picklable for a pool."""
    pz, px, rho, gpu_chunk, check, resume = task
    d = Path(pz).parent
    name = d.name
    try:
        if resume and not check and (d / MARKER).exists():
            return ("skip", name, None)
        cfg = ProjectionConfig(pixel_size=px, rho=rho)
        xyz = np.load(pz)["xyz"].astype(np.float64)
        depth, _ztop, _org = _project(xyz, cfg, gpu_chunk)
        depth = depth.astype(np.float32)
        if check:
            op = d / "depth_full.npy"
            if not op.exists():
                return ("noold", name, None)
            old = np.load(op)
            if old.shape == depth.shape:
                return ("cmp", name, (_corr(depth, old), _corr(depth, old.T)))
            return ("shape", name, (old.shape, depth.shape))
        np.save(d / "depth_full.npy", depth)
        if resume:
            (d / MARKER).touch()
        return ("ok", name, None)
    except Exception as e:
        return ("fail", name, f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prep", required=True,
                    help="preprocessed root containing per-tile sub-dirs")
    ap.add_argument("--gpu_chunk", type=int, default=24000)
    ap.add_argument("--workers", type=int, default=1,
                    help="processes sharing the GPU (try 4-8). 1 = serial.")
    ap.add_argument("--resume", action="store_true",
                    help="skip tiles already rebuilt (writes a .reproj_done "
                         "marker); lets an interrupted rebuild restart")
    ap.add_argument("--glob", default="*/pts.npz",
                    help="glob (relative to --prep) for the cached point files")
    ap.add_argument("--check", action="store_true",
                    help="dry run: rebuild in memory and report corr(new, old) "
                         "and corr(new, old.T) to confirm the old cache was the "
                         "transposed map -- writes nothing")
    ap.add_argument("--verbose", action="store_true",
                    help="print a line per tile instead of just the progress bar")
    a = ap.parse_args()

    cfg_y = yaml.safe_load(open(a.config))
    px = float(cfg_y["projection"]["pixel_size"]); rho = float(cfg_y["projection"]["rho"])
    root = Path(a.prep)
    tiles = sorted(root.glob(a.glob))
    if not tiles:
        print(f"no pts.npz found under {root} (glob '{a.glob}')")
        sys.exit(1)
    print(f"{'CHECK (no writes)' if a.check else 'REBUILD'}: {len(tiles)} tiles "
          f"@ px={px} rho={rho}  workers={a.workers}"
          f"{'  resume' if a.resume else ''}", flush=True)

    tasks = [(str(pz), px, rho, a.gpu_chunk, a.check, a.resume) for pz in tiles]

    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None

    if a.workers > 1 and not a.verbose:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(a.workers)
        results = pool.imap_unordered(_work, tasks, chunksize=4)
    else:
        results = map(_work, tasks)
        pool = None

    n = dict(ok=0, skip=0, cmp=0, shape=0, noold=0, fail=0)
    cs, csT = [], []
    bar = (tqdm(total=len(tasks), unit="tile", dynamic_ncols=True,
                desc="checking" if a.check else "reprojecting")
           if (tqdm and not a.verbose) else None)
    for i, (status, name, payload) in enumerate(results, 1):
        n[status] += 1
        if status == "cmp":
            c, cT = payload; cs.append(c); csT.append(cT)
            if a.verbose:
                print(f"[{i}/{len(tasks)}] {name}: corr(new,old)={c:+.3f}  "
                      f"corr(new,old.T)={cT:+.3f}", flush=True)
        elif status == "shape" and a.verbose:
            print(f"[{i}/{len(tasks)}] {name}: shape {payload[0]}->{payload[1]} "
                  f"(non-square clip fix)", flush=True)
        elif status == "fail":
            print(f"[{i}/{len(tasks)}] {name}: FAILED {payload}", flush=True)
        if bar is not None:
            bar.update(1)
            if a.check and (cs or n["shape"]):
                frac = (sum(v > 0.9 for v in csT) + n["shape"]) / max(len(cs) + n["shape"], 1)
                bar.set_postfix(transpose_confirmed=f"{100*frac:.0f}%", refresh=False)
            elif not a.check and a.resume and n["skip"]:
                bar.set_postfix(skipped=n["skip"], refresh=False)
    if bar is not None:
        bar.close()
    if pool is not None:
        pool.close(); pool.join()

    if a.check:
        if cs:
            n_cmp = len(cs); hiT = sum(v > 0.9 for v in csT)
            print(f"\nsquare tiles compared: {n_cmp}")
            print(f"  median corr(new,old)   = {np.nanmedian(cs):+.3f}  "
                  f"(≈0 expected -- old was transposed)")
            print(f"  median corr(new,old.T) = {np.nanmedian(csT):+.3f}")
            print(f"  tiles with corr(new,old.T) > 0.9 (clear transpose): "
                  f"{hiT}/{n_cmp} ({100*hiT/n_cmp:.0f}%)")
            print("  (flat/low-relief tiles have near-featureless depth maps, so "
                  "their correlations are noise -- textured tiles are the proof.)")
        if n["shape"]:
            print(f"non-square tiles (shape flips H<->W under transpose): "
                  f"{n['shape']} -- also confirm the old cache was transposed")
        if n["noold"]:
            print(f"tiles with no existing depth_full.npy: {n['noold']}")
    verb = "checked" if a.check else "depth maps rebuilt in place"
    extra = (f", {n['skip']} skipped" if n["skip"] else "") + \
            (f", {n['fail']} failed" if n["fail"] else "")
    print(f"\ndone: {n['ok'] + n['cmp'] + n['shape'] + n['noold']}/{len(tasks)} "
          f"{verb}{extra}" + (" (nothing written)" if a.check else ""))


if __name__ == "__main__":
    main()
