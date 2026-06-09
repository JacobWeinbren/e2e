#!/usr/bin/env python3
"""Stratify the pair cache by MEASURED TERRAIN, not a learned scene
model. CHANGES #59.

Classes (precedence order):
  0 Coastal -- tile centre within --coast-km of the coastline
               (from an England/GB boundary GeoJSON in WGS84), or,
               without a GeoJSON, a proxy: low elevation + no-return
               water voids
  1 Steep   -- p90 slope of the (smoothed) GT >= --steep-deg
  2 Flat    -- everything else
(The detrended-roughness metric is still computed and written to the
manifest, but it is NOT a class: at sane thresholds it isolated ~15
tiles, and one-tile classes under weighted sampling are poison.)

Writes manifest.csv with tile_id, scene, scene_name PLUS the raw
metrics (slope_p90, rough_m, coast_km, zmin, cover) so future re-cuts
need no recompute. Run 05_stratify afterwards to build the split.

Usage:
  pip install shapely pyproj          # only needed for --coast-geojson
  python scripts/15_terrain_stratify.py --root /root/uk_prep_pairs_eadtm \
      [--coast-geojson /root/uk_raw/england.geojson] [--workers 16] \
      [--steep-deg 12] [--coast-km 1.5]
"""
import argparse, csv, os, re, traceback
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import uniform_filter

PS = 0.5
TPX = 256
_GL = "ABCDEFGHJKLMNOPQRSTUVWXYZ"          # OSGB letters (no I)


def crs_of(gj, bounds, override=None):
    """Best-effort CRS: explicit override > GeoJSON 'crs' member >
    Esri 'spatialReference' > coordinate-magnitude heuristic."""
    if override:
        return int(override)
    name = str(gj.get("crs", {}).get("properties", {}).get("name", ""))
    m = re.search(r"(\d{4,5})", name)
    if m:
        return int(m.group(1))
    sr = gj.get("spatialReference", {})
    w = sr.get("latestWkid") or sr.get("wkid")
    if w:
        return int(w)
    return (4326 if (abs(bounds[0]) <= 180 and abs(bounds[2]) <= 180
                     and abs(bounds[1]) <= 90 and abs(bounds[3]) <= 90)
            else 27700)


def extract_geoms(gj):
    """Polygons from GeoJSON OR Esri JSON (ArcGIS f=json uses 'rings'
    instead of GeoJSON 'type'/'coordinates'). Esri inner rings (holes)
    are unioned away, which is fine for coast distance."""
    from shapely.geometry import shape, Polygon
    out = []
    feats = gj["features"] if "features" in gj else [gj]
    for f in feats:
        g = f.get("geometry")
        if g is None and ("rings" in f or "type" in f):
            g = f
        if not g:
            continue
        if "rings" in g:                       # Esri JSON polygon
            for r in g["rings"]:
                if len(r) >= 4:
                    out.append(Polygon(r))
        elif "type" in g:                      # GeoJSON
            out.append(shape(g))
    return out


def coast_target(geoms):
    """Distance target from mixed geometry: LINE geometries ARE the
    coastline and are used as-is; polygons contribute their outlines.
    NB: .boundary of a CLOSED LineString is EMPTY (the mod-2 rule --
    rings have no endpoints), which is exactly how a lines-only
    coastline file produced all-NaN distances."""
    from shapely.ops import unary_union
    parts = [g.boundary if g.geom_type in ("Polygon", "MultiPolygon")
             else g for g in geoms]
    return unary_union(parts)


def osgb_en(ref):
    """1 km grid ref like 'SU4400' -> (easting, northing) of SW corner."""
    a, b = _GL.index(ref[0]), _GL.index(ref[1])
    e = (a % 5) * 500000 - 1000000 + (b % 5) * 100000
    n = (4 - a // 5) * 500000 - 500000 + (4 - b // 5) * 100000
    return e + int(ref[2:4]) * 1000, n + int(ref[4:6]) * 1000


def tile_metrics(td):
    gt = np.load(os.path.join(td, "gt_dem_full.npy"))
    gs = uniform_filter(gt, 5)
    gy, gx = np.gradient(gs, PS)
    s90 = float(np.nanpercentile(np.degrees(
        np.arctan(np.hypot(gx, gy))), 90))
    rough = float(np.nanstd(gt - uniform_filter(gt, 9)))
    zmin = float(np.nanpercentile(gt, 2))
    pts = np.load(os.path.join(td, "pts.npz"))
    xi = np.clip((pts["xyz"][:, 0] / PS).astype(int), 0, TPX - 1)
    yi = np.clip((pts["xyz"][:, 1] / PS).astype(int), 0, TPX - 1)
    cover = float(len(np.unique(yi * TPX + xi)) / (TPX * TPX))
    return s90, rough, zmin, cover


def classify(s90, coast_km, zmin, cover, steep_deg, coast_lim):
    if coast_km is not None:
        coastal = coast_km <= coast_lim
    else:                                   # proxy: low + watery voids
        coastal = (zmin < 5.0) and (cover < 0.90)
    if coastal:
        return 0, "Coastal"
    if s90 >= steep_deg:
        return 1, "Steep"
    return 2, "Flat"


def _one(td):
    try:
        return os.path.basename(td), tile_metrics(td)
    except FileNotFoundError:
        return os.path.basename(td), None    # interrupted-prep straggler
    except Exception:
        traceback.print_exc()
        return os.path.basename(td), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--coast-geojson", default=None)
    ap.add_argument("--coast-crs", type=int, default=None,
                    help="EPSG of the GeoJSON (auto-detected if omitted)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--steep-deg", type=float, default=12.0)
    ap.add_argument("--coast-km", type=float, default=1.5)
    a = ap.parse_args()
    tiles = [os.path.join(a.root, d) for d in sorted(os.listdir(a.root))
             if os.path.isdir(os.path.join(a.root, d))]
    print(f"{len(tiles)} tile dirs")

    cell_km = {}
    if a.coast_geojson:
        import json
        from shapely.geometry import shape, Point
        from shapely.ops import transform, unary_union
        import pyproj
        gj = json.load(open(a.coast_geojson))
        geoms = extract_geoms(gj)
        if not geoms:
            raise SystemExit(
                "[15] FATAL: no polygon geometry found in "
                f"{a.coast_geojson}\n"
                f"      top-level keys: {sorted(gj)[:10]}\n"
                "      expected GeoJSON features or Esri-JSON 'rings'")
        geom = unary_union(geoms)
        if geom.is_empty or not np.all(np.isfinite(geom.bounds)):
            raise SystemExit(
                f"[15] FATAL: coast geometry unusable "
                f"(empty={geom.is_empty}, bounds={geom.bounds})")
        crs_in = crs_of(gj, geom.bounds, a.coast_crs)
        coast = coast_target(geoms)
        if coast.is_empty:
            raise SystemExit("[15] FATAL: coastline empty after"
                             " outline extraction")
        if crs_in == 27700:
            bnd = coast
        else:
            tr = pyproj.Transformer.from_crs(crs_in, 27700,
                                             always_xy=True).transform
            bnd = transform(tr, coast)
        print(f"coastline: EPSG:{crs_in}  geoms={len(geoms)}  "
              f"bounds(27700)="
              f"{tuple(int(b) for b in bnd.bounds)}", flush=True)
        cells = sorted({os.path.basename(t).split("_")[0]
                        for t in tiles})
        print(f"coast distance for {len(cells)} cells ...")
        for c in cells:
            e, n = osgb_en(c)
            cell_km[c] = bnd.distance(Point(e + 500, n + 500)) / 1000.0
        _d = sorted(cell_km.values())
        print(f"cell coast distance: min={_d[0]:.1f} km  "
              f"med={_d[len(_d) // 2]:.1f} km")
        if not np.isfinite(_d[0]) or _d[0] > 5.0:
            raise SystemExit(
                "[15] FATAL: nearest cell is "
                f"{_d[0]:.1f} km from this 'coast' -- the boundary file"
                " is wrong (CRS/content). Refusing to write a"
                " degenerate manifest. Inspect with:"
                " head -c 400 " + a.coast_geojson)
    else:
        print("no --coast-geojson: using low-elevation + water-void"
              " proxy for Coastal")

    rows, n = [], {"Coastal": 0, "Steep": 0, "Flat": 0, "error": 0}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (tid, m) in enumerate(ex.map(_one, tiles, chunksize=64)):
            if m is None:
                n["error"] += 1
                continue
            s90, rough, zmin, cover = m
            ck = cell_km.get(tid.split("_")[0]) if cell_km else None
            sc, sn = classify(s90, ck, zmin, cover,
                              a.steep_deg, a.coast_km)
            rows.append((tid, sc, sn, f"{s90:.2f}", f"{rough:.3f}",
                         "" if ck is None else f"{ck:.2f}",
                         f"{zmin:.2f}", f"{cover:.3f}"))
            n[sn] += 1
            if i % 500 == 0:
                print(f"  {i}/{len(tiles)}", end="\r", flush=True)
    with open(os.path.join(a.root, "manifest.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile_id", "scene", "scene_name", "slope_p90",
                    "rough_m", "coast_km", "zmin", "cover"])
        w.writerows(rows)
    tot = max(len(rows), 1)
    print("\nterrain distribution:")
    for k in ("Coastal", "Steep", "Flat"):
        print(f"   {k:8s}: {n[k]:7d}  ({100.0 * n[k] / tot:.1f}%)")
    if n["error"]:
        print(f"   errors  : {n['error']}")
    print(f"manifest -> {os.path.join(a.root, 'manifest.csv')}")
    print("next: bash scripts/05_stratify.sh configs/defra_eadtm.yaml")


if __name__ == "__main__":
    main()
