#!/usr/bin/env python3
"""Diagnose why ``sample_external_dtm`` returns None for a tile.

It checks, in order, the three things that make the sampler give up:
  1. rasterio not importable        (silent None for EVERY tile)
  2. no GeoTIFF intersects the tile  (coverage / CRS mismatch)
  3. <5% finite after sampling       (nodata handling)

Run it against a cell you actually downloaded, e.g.:

    python scripts/24_probe_dtm.py --gt-dtm-root /root/uk_dtm --year 2022 --cell SS32se
    python scripts/24_probe_dtm.py --gt-dtm-root /root/uk_dtm --year 2019 --cell TA1874
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

_GL = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def osgb_en(ref):
    a, b = _GL.index(ref[0]), _GL.index(ref[1])
    e = (a % 5) * 500000 - 1000000 + (b % 5) * 100000
    n = (4 - a // 5) * 500000 - 500000 + (4 - b // 5) * 100000
    return e + int(ref[2:4]) * 1000, n + int(ref[4:6]) * 1000


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dtm-root", required=True)
    ap.add_argument("--year", required=True)
    ap.add_argument("--cell", default="TA1874", help="OSGB cell, e.g. SS32se->use a 1km like SS3020")
    ap.add_argument("--pixel-size", type=float, default=0.5, help="prep PS (default 0.5)")
    ap.add_argument("--span-m", type=float, default=1000.0, help="probe window size (m)")
    a = ap.parse_args()

    print("== 1. rasterio ==")
    try:
        import rasterio
        from rasterio.merge import merge as rio_merge   # noqa: F401
        print(f"   OK  rasterio {rasterio.__version__}")
    except Exception as e:
        print(f"   MISSING: {e!r}")
        print("   FIX:  pip install rasterio")
        print("   (this alone makes sample_external_dtm return None for EVERY tile)")
        return

    cdir = os.path.join(a.gt_dtm_root, str(a.year), "dtm")
    files = []
    for pat in ("*.tif", "*.tiff", "*.TIF"):
        files += glob.glob(os.path.join(cdir, "**", pat), recursive=True)
    print(f"== 2. files in {cdir} ==")
    print(f"   {len(files)} GeoTIFFs")
    if not files:
        print("   -> nothing for this year; choose a --year you actually downloaded")
        return

    if not (len(a.cell) == 6 and a.cell[2:].isdigit()):
        print(f"   note: --cell '{a.cell}' is not a 1km ref (2 letters + 4 digits); "
              "give e.g. SS3020, TA1874")
        return
    ox, oy = osgb_en(a.cell)
    W = H = int(a.span_m / a.pixel_size)
    minx, maxx = ox, ox + W * a.pixel_size
    miny, maxy = oy, oy + H * a.pixel_size
    print(f"== 3. tile bbox for {a.cell} ==")
    print(f"   x[{minx:.0f}, {maxx:.0f}]  y[{miny:.0f}, {maxy:.0f}]  (EPSG:27700)")

    inter, opened = [], 0
    for fp in files:
        try:
            ds = rasterio.open(fp)
        except Exception as e:
            print(f"   [open-fail] {os.path.basename(fp)}: {e}")
            continue
        opened += 1
        b = ds.bounds
        if not (b.right < minx or b.left > maxx or b.top < miny or b.bottom > maxy):
            inter.append((fp, b, ds.nodata, ds.crs))
        ds.close()
    print(f"== 4. intersecting files: {len(inter)} (of {opened} opened) ==")
    for fp, b, nod, crs in inter[:5]:
        print(f"   {os.path.basename(fp)}  crs={crs} nodata={nod} "
              f"x[{b.left:.0f},{b.right:.0f}] y[{b.bottom:.0f},{b.top:.0f}]")
    if not inter:
        print("   -> NO overlap. Sample of file bounds (check CRS / coords):")
        for fp in files[:5]:
            ds = rasterio.open(fp); b = ds.bounds
            print(f"     {os.path.basename(fp)} crs={ds.crs} "
                  f"x[{b.left:.0f},{b.right:.0f}] y[{b.bottom:.0f},{b.top:.0f}]")
            ds.close()
        return

    from e2e_dem_gf.data.gt_dtm import sample_external_dtm
    out = sample_external_dtm(cdir, (ox, oy), a.pixel_size, H, W)
    print("== 5. sample_external_dtm ==")
    if out is None:
        print("   -> None despite intersecting files: <5% finite after sampling.")
        print("   Likely nodata: look at the nodata values above; raw min/max:")
        win = rio_merge([rasterio.open(fp) for fp, *_ in inter],
                        bounds=(minx, miny, maxx, maxy), res=a.pixel_size)[0][0]
        print(f"   raw merged z[min {np.min(win):.2f}, max {np.max(win):.2f}]")
    else:
        fin = np.isfinite(out)
        print(f"   -> array OK: finite {100 * fin.mean():.1f}%  "
              f"z[min {np.nanmin(out):.2f}, max {np.nanmax(out):.2f}] m")
        print("   EA DTM matches this tile. If prep still skipped it, the gap is")
        print("   per-sub-tile (some years lack coverage) -- try other cells/years.")


if __name__ == "__main__":
    main()
