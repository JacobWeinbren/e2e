#!/usr/bin/env python3
"""Render the cache GT DTM (our Delaunay-linear TIN over EA class-2) as a
per-SCENE mosaic, to diagnose whether cliffs are a crisp step or a smoothed
ramp (CHANGES #61).

For each cell in selection.json, every cache tile (gt_dem_full.npy, 256 px =
128 m, abutting) is placed at its (r,c) slot into one scene mosaic, then drawn
three ways: coloured elevation, hillshade (a smoothed cliff shows a gradient,
a real step shows a crisp bright/dark edge), and an elevation cross-section
along the steepest line (the clearest ramp-vs-step view). Voids (no ground
returns -- exactly where a cliff face loses its class-2 points) render white.

    python scripts/19_render_gt_scene.py --root /root/uk_prep_pairs \\
        --sel /root/uk_raw/steepcoast/selection.json \\
        --out-dir /root/steepcoast_gt
"""
import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np

TPX = 256
PXL = 0.5


def parse_rc(tile_id):
    m = re.search(r"_r(\d+)c(\d+)$", tile_id)
    return (int(m.group(1)), int(m.group(2))) if m else None


def build_mosaic(tiles):
    """tiles: list of (r, c, arr[256,256]) -> (mosaic, rmin, cmin)."""
    rs = [r for r, _, _ in tiles]
    cs = [c for _, c, _ in tiles]
    rmin, cmin = min(rs), min(cs)
    H = (max(rs) - rmin + 1) * TPX
    W = (max(cs) - cmin + 1) * TPX
    mos = np.full((H, W), np.nan, np.float32)
    for r, c, a in tiles:
        y0 = (r - rmin) * TPX
        x0 = (c - cmin) * TPX
        mos[y0:y0 + TPX, x0:x0 + TPX] = a
    return mos, rmin, cmin


def steepest_line(dem):
    """Pick the row/col with the largest finite elevation range -> the line
    that best crosses the cliff. Returns (axis, index)."""
    with np.errstate(all="ignore"):
        rng_r = np.nanmax(dem, axis=1) - np.nanmin(dem, axis=1)
        rng_c = np.nanmax(dem, axis=0) - np.nanmin(dem, axis=0)
    rr = np.nanmax(rng_r) if np.isfinite(rng_r).any() else -1
    cc = np.nanmax(rng_c) if np.isfinite(rng_c).any() else -1
    if rr >= cc:
        return 0, int(np.nanargmax(rng_r))
    return 1, int(np.nanargmax(rng_c))


def render_cell(cell, tiles, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    mos, rmin, cmin = build_mosaic(tiles)
    finite = np.isfinite(mos)
    fill = np.nanmean(mos) if finite.any() else 0.0
    flat = np.where(finite, mos, fill)
    ls = LightSource(azdeg=315, altdeg=45)
    hs = ls.hillshade(flat, vert_exag=2.0, dx=PXL, dy=PXL)
    hs = np.where(finite, hs, np.nan)
    axis, idx = steepest_line(mos)
    line = mos[idx, :] if axis == 0 else mos[:, idx]
    dist = np.arange(len(line)) * PXL

    fig, ax = plt.subplots(1, 3, figsize=(20, 6.2))
    im0 = ax[0].imshow(mos, cmap="terrain", origin="lower")
    ax[0].set_title(f"{cell} GT DTM (TIN over EA class-2)  "
                    f"{len(tiles)} tiles")
    plt.colorbar(im0, ax=ax[0], fraction=0.046, label="elevation (m)")
    ax[1].imshow(hs, cmap="gray", origin="lower")
    lbl = f"row {idx}" if axis == 0 else f"col {idx}"
    if axis == 0:
        ax[1].axhline(idx, color="red", lw=0.8)
    else:
        ax[1].axvline(idx, color="red", lw=0.8)
    ax[1].set_title(f"hillshade (steepest line: {lbl})")
    ax[2].plot(dist, line, color="firebrick", lw=1.2)
    ax[2].set_xlabel("distance along steepest line (m)")
    ax[2].set_ylabel("GT elevation (m)")
    ax[2].set_title("cliff cross-section (ramp = smoothed, step = sharp)")
    ax[2].grid(alpha=0.3)
    for a in ax[:2]:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    outp = os.path.join(out_dir, f"{cell}_gt.png")
    fig.savefig(outp, dpi=110, bbox_inches="tight")
    plt.close(fig)
    rng = float(np.nanmax(line) - np.nanmin(line)) if np.isfinite(
        line).any() else 0.0
    print(f"  {cell}: {len(tiles)} tiles, mosaic {mos.shape}, "
          f"cliff line range {rng:.1f} m -> {os.path.basename(outp)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out-dir", default="/root/steepcoast_gt")
    a = ap.parse_args()
    sel = json.load(open(a.sel))
    cells = sorted({s["cell"] for s in sel})
    os.makedirs(a.out_dir, exist_ok=True)
    for cell in cells:
        tiles = []
        for d in sorted(os.listdir(a.root)):
            if not d.startswith(cell + "_"):
                continue
            rc = parse_rc(d)
            gp = os.path.join(a.root, d, "gt_dem_full.npy")
            if rc is None or not os.path.exists(gp):
                continue
            tiles.append((rc[0], rc[1], np.load(gp)))
        if not tiles:
            print(f"  {cell}: no cache tiles found; skip")
            continue
        render_cell(cell, tiles, a.out_dir)
    print(f"[19] wrote scene GT renders to {a.out_dir}")


if __name__ == "__main__":
    main()
