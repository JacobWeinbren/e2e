#!/usr/bin/env python3
"""Select a terrain-stratified subset of 5 km OSGB tiles to download.

The Environment Agency caps download speed, so fetching every cell's DTM is
impractical. One 5 km tile (e.g. ``TA17se``) covers ~25 of the 1 km cells in
``pairs_manifest.csv``, so a handful of well-chosen tiles still yields plenty of
training crops. This tool ranks each 5 km tile by terrain *relief* (the z-range
of its point clouds, read straight from the LAZ/COPC headers -- no points are
decoded) and keeps ``--tiles`` of them, oversampling the steepest/most coastal
tiles (``--steep-frac``) because the cliff cases are the whole reason for the
EA-DTM pivot, while still spanning flat and moderate terrain for balance.

It writes a reduced manifest with the *same columns* as the input, containing
every pair whose cell falls in a selected tile. Feed it to both stages:

    python scripts/23_select_cells.py \\
        --pairs /root/uk_raw/pairs_manifest.csv \\
        --out   /root/uk_raw/pairs_selected.csv \\
        --raw-dir /root/uk_raw --tiles 20 --steep-frac 0.6

    python scripts/22_fetch_dtm.py --from-manifest /root/uk_raw/pairs_selected.csv \\
        --out-dir /root/uk_dtm --years 2015 2016 2017 2018 2019 2020 2021 2022

    python scripts/12_prep_pairs.py --pairs /root/uk_raw/pairs_selected.csv \\
        --out /root/uk_prep_pairs_eadtm --gt-dtm-root /root/uk_dtm --workers 16
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys
from collections import defaultdict

CELL_RE = re.compile(r"[A-Z]{2}\d{4}")
_GL = "ABCDEFGHJKLMNOPQRSTUVWXYZ"           # OSGB grid letters ('I' omitted)

# rough per-tile-per-year download size seen in practice (composite + per-survey
# tiles for one 5 km tile, one year) -- used only for the volume estimate.
_MB_PER_TILE_YEAR = 65.0


def osgb_en(ref):
    """SW-corner easting/northing (metres) of a 2-letter+4-digit 1 km cell."""
    a, b = _GL.index(ref[0]), _GL.index(ref[1])
    e = (a % 5) * 500000 - 1000000 + (b % 5) * 100000
    n = (4 - a // 5) * 500000 - 500000 + (4 - b // 5) * 100000
    return e + int(ref[2:4]) * 1000, n + int(ref[4:6]) * 1000


def cell_to_5km(cell):
    """Map a 1 km cell (e.g. ``TA1874``) to its 5 km tile (e.g. ``TA17se``)."""
    e, n = osgb_en(cell)
    letters = cell[:2]
    e10 = (e % 100000) // 10000
    n10 = (n % 100000) // 10000
    ew = "e" if (e % 10000) >= 5000 else "w"
    ns = "n" if (n % 10000) >= 5000 else "s"
    return f"{letters}{e10}{n10}{ns}{ew}"


def cell_of(row):
    """Extract the OSGB cell from a manifest row (``cell`` or ``tile_id``)."""
    c = row.get("cell") or (row.get("tile_id") or "").split("_")[0]
    return c if CELL_RE.fullmatch(c or "") else None


def select_tiles(reliefs, k, steep_frac=0.5, seed=0):
    """Pick ``k`` tiles: the top ``steep_frac`` by relief, the rest spread evenly
    across the remaining relief range so flat/moderate terrain stays represented.

    ``reliefs`` maps tile -> relief (NaN sorts last). Returns a list of tiles.
    """
    def key(kv):
        v = kv[1]
        return (-(v if v == v else float("-inf")), kv[0])   # NaN -> last
    tiles = [t for t, _ in sorted(reliefs.items(), key=key)]
    k = min(k, len(tiles))
    if k <= 0:
        return []
    n_high = min(k, round(steep_frac * k))
    high, rest = tiles[:n_high], tiles[n_high:]
    n_rest = k - n_high
    chosen = list(high)
    if n_rest > 0 and rest:
        if n_rest >= len(rest):
            chosen += rest
        else:
            step = len(rest) / n_rest
            picked, j = [], 0
            for i in range(n_rest):
                idx = min(len(rest) - 1, int(i * step))
                if rest[idx] not in picked:
                    picked.append(rest[idx])
            while len(picked) < n_rest and j < len(rest):     # fill any gaps
                if rest[j] not in picked:
                    picked.append(rest[j])
                j += 1
            chosen += picked
    return chosen


def _resolve_path(curr_path, cell, raw_dir):
    if curr_path and os.path.exists(curr_path):
        return curr_path
    if raw_dir:
        hits = glob.glob(os.path.join(raw_dir, "**", f"*{cell}*"), recursive=True)
        hits = [h for h in hits if h.lower().endswith((".laz", ".las"))]
        if hits:
            return hits[0]
    return curr_path


def _read_relief(path):
    """z-range (metres) from a LAZ/COPC header. Header-only; no points read."""
    import laspy
    with laspy.open(path) as f:
        h = f.header
        return float(h.maxs[2] - h.mins[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="input pairs_manifest.csv")
    ap.add_argument("--out", help="output reduced manifest (omit with --print-only)")
    ap.add_argument("--tiles", type=int, default=20,
                    help="number of 5 km tiles to keep (default 20)")
    ap.add_argument("--steep-frac", type=float, default=0.5,
                    help="fraction of tiles taken from the highest-relief group "
                         "(default 0.5; raise toward 1.0 to favour cliffs)")
    ap.add_argument("--by", choices=["relief", "random"], default="relief",
                    help="ranking: terrain relief (default) or random")
    ap.add_argument("--probe-per-tile", type=int, default=3,
                    help="cells per tile to read headers from for relief (default 3)")
    ap.add_argument("--raw-dir", help="COPC root, to resolve paths if the "
                    "manifest's curr_path is missing/relative")
    ap.add_argument("--relief-cache", help="JSON cache of tile->relief")
    ap.add_argument("--max-pairs-per-tile", type=int, default=0,
                    help="optional cap on pairs kept per tile (0 = no cap)")
    ap.add_argument("--years", nargs="*", help="years (only for the size estimate)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sort", choices=["relief", "none"], default="relief",
                    help="order the output manifest steepest-tile-first "
                         "(default) so a timeout-bounded fetch gets the "
                         "best tiles first")
    ap.add_argument("--print-only", action="store_true",
                    help="show the selection + estimate without writing --out")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    if not rows:
        sys.exit("[23] empty manifest")
    fields = rows[0].keys()

    tile_cells = defaultdict(list)        # tile -> [(cell, curr_path), ...]
    for r in rows:
        c = cell_of(r)
        if c:
            tile_cells[cell_to_5km(c)].append((c, r.get("curr_path", "")))
    n_tiles = len(tile_cells)
    print(f"[23] {len(rows)} pairs span {n_tiles} distinct 5 km tiles")

    cache = {}
    if a.relief_cache and os.path.exists(a.relief_cache):
        cache = json.load(open(a.relief_cache))

    reliefs = {}
    rng = random.Random(a.seed)
    if a.by == "random":
        for t in tile_cells:
            reliefs[t] = rng.random()
    else:
        read = miss = 0
        for t, cps in tile_cells.items():
            if t in cache:
                reliefs[t] = cache[t]
                continue
            vals = []
            seen = set()
            for cell, cp in cps:
                if cell in seen:
                    continue
                seen.add(cell)
                if len(vals) >= a.probe_per_tile:
                    break
                p = _resolve_path(cp, cell, a.raw_dir)
                try:
                    vals.append(_read_relief(p))
                    read += 1
                except Exception:
                    miss += 1
            reliefs[t] = max(vals) if vals else float("nan")
            cache[t] = reliefs[t]
        if a.relief_cache:
            json.dump(cache, open(a.relief_cache, "w"))
        print(f"[23] relief: read {read} headers ({miss} unreadable)")
        if all(v != v for v in reliefs.values()):
            print("[23] WARN: no headers readable (laspy/paths?) -> random ranking",
                  file=sys.stderr)
            for t in reliefs:
                reliefs[t] = rng.random()

    selected = select_tiles(reliefs, a.tiles, a.steep_frac, a.seed)
    sel = set(selected)

    kept, per_tile = [], defaultdict(int)
    for r in rows:
        c = cell_of(r)
        if not c or cell_to_5km(c) not in sel:
            continue
        t = cell_to_5km(c)
        if a.max_pairs_per_tile and per_tile[t] >= a.max_pairs_per_tile:
            continue
        per_tile[t] += 1
        kept.append(r)

    if a.sort == "relief":
        def _tk(r):
            t5 = cell_to_5km(cell_of(r))
            v = reliefs.get(t5, float("nan"))
            return (-(v if v == v else float("-inf")), t5, cell_of(r))
        kept.sort(key=_tk)
    uniq_cells = {cell_of(r) for r in kept}
    if a.years:
        n_years = len(set(a.years))
    else:
        yrs = set()
        for r in kept:
            yrs.add(r.get("curr_year", ""))
            yrs.add(r.get("prior_year", ""))
        n_years = len([y for y in yrs if y]) or 1
    est_gb = len(selected) * n_years * _MB_PER_TILE_YEAR / 1024.0

    print(f"[23] selected {len(selected)} tiles "
          f"(steep-frac {a.steep_frac}, by {a.by}):")
    for t in selected:
        v = reliefs.get(t, float("nan"))
        rv = f"{v:6.1f} m" if v == v else "   n/a"
        print(f"        {t}  relief {rv}  ({per_tile.get(t, 0)} pairs)")
    print(f"[23] -> {len(kept)} pairs / {len(uniq_cells)} unique cells")
    print(f"[23] est. download <= {est_gb:.1f} GB over {n_years} years "
          f"(upper bound; ~{est_gb * 1024 / 2 / 60:.0f} min at 2 MB/s -- "
          f"many tiles lack some years, so real is less)")
    if est_gb > 14:
        print("[23] tip: wrap the fetch in `timeout 2h ...`; the manifest is "
              "steepest-first so a 2 h run keeps the best tiles, and "
              "_done_cells.v2.txt resumes the rest later")

    if a.print_only or not a.out:
        print("[23] print-only: no file written")
        return
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        w.writerows(kept)
    print(f"[23] wrote {a.out}")
    print(f"[23] next: 22_fetch_dtm.py --from-manifest {a.out} --out-dir /root/uk_dtm ...")


if __name__ == "__main__":
    main()
