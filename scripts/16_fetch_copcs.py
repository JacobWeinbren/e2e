#!/usr/bin/env python3
"""Select steep-coastal tiles and fetch their parent COPCs from the public
flai open-lidar-data bucket (CHANGES #60, key-resolution hardened #60b).

Steep-coastal = the cliff intersection: tiles whose MEASURED metrics put them
both near the coast AND on steep ground (the scene label is exclusive, the
metrics are not). Reads the terrain manifest (15_terrain_stratify) for
slope_p90 / coast_km.

S3 keys are resolved from AWS robustly, in order:
  1. --index epoch_index.csv (10_index_epochs: cell,year,key,bytes)
  2. --pairs-manifest pairs_manifest.csv (11_download_pairs: curr_key)
  3. LIVE bucket listing of data/UK/DEFRA/LIDAR_{year}/copc/ (anonymous
     ListObjectsV2 over HTTPS) -- the authoritative source; used for any
     cell the local files do not cover (e.g. a manifest rebuilt from disk
     that dropped the key columns).

    python scripts/16_fetch_copcs.py \
        --terrain-manifest /root/uk_prep_pairs/manifest.csv \
        --out-dir /root/uk_raw/steepcoast --n 10 \
        --coast-km 1.0 --steep-deg 12

Writes <out-dir>/selection.json -> [{tile_id, cell, curr_year, copc}].
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BUCKET = "https://open-lidar-data.s3.eu-central-1.amazonaws.com/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
CELL_RE = re.compile(r"([A-Z]{2}\d{4})")


# ---- selection -----------------------------------------------------------
def select_steep_coastal(rows, coast_km, steep_deg, n):
    """Filter to near-coast AND steep; rank steepest-then-closest first."""
    out = []
    for r in rows:
        try:
            ck = float(r.get("coast_km", "") or "nan")
            sp = float(r.get("slope_p90", "") or "nan")
        except ValueError:
            continue
        if ck == ck and sp == sp and ck <= coast_km and sp >= steep_deg:
            out.append((sp, ck, r["tile_id"]))
    out.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [t[2] for t in out[:n]]


def select_other(rows, coast_km, steep_deg, n_flat, n_steep_inland,
                 exclude=None):
    """'Other' terrain to contrast the steep-coastal set: inland-steep
    (steep but away from the coast) and flat. -> [(tile_id, category)]."""
    exclude = exclude or set()
    inland, flat = [], []
    for r in rows:
        t = r["tile_id"]
        if t in exclude:
            continue
        try:
            ck = float(r.get("coast_km", "") or "nan")
            sp = float(r.get("slope_p90", "") or "nan")
        except ValueError:
            continue
        if sp != sp:
            continue
        away = (ck != ck) or (ck > coast_km)   # not near the coast
        if sp >= steep_deg and away:
            inland.append((sp, t))
        elif sp < steep_deg and away:
            flat.append((sp, t))
    inland.sort(key=lambda z: -z[0])           # steepest inland first
    flat.sort(key=lambda z: z[0])              # flattest first
    out = [(t, "inland_steep") for _, t in inland[:n_steep_inland]]
    out += [(t, "flat") for _, t in flat[:n_flat]]
    return out


def find_local_copc(raw_root, cell, year):
    """Existing parent COPC under raw_root/year matching the cell, so a
    304 GB archive already on disk is reused instead of re-downloaded."""
    import glob
    d = os.path.join(raw_root, str(year))
    if not os.path.isdir(d):
        return None
    for q in sorted(glob.glob(os.path.join(d, "*.laz"))
                    + glob.glob(os.path.join(d, "*.las"))):
        if cell_of(os.path.basename(q)) == cell:
            return q
    return None


def parse_cell_year(tile_id):
    """'SW9072_2019_2022_r7c7' -> ('SW9072', '2022')."""
    p = tile_id.split("_")
    return p[0], p[2]


# ---- bucket listing (anonymous) ------------------------------------------
def parse_list(xml_text):
    """ListObjectsV2 XML -> ([(key, bytes)], next_token | None)."""
    r = ET.fromstring(xml_text)
    keys = [(c.find(NS + "Key").text, int(c.find(NS + "Size").text))
            for c in r.findall(NS + "Contents")]
    trunc = (r.findtext(NS + "IsTruncated") or "false") == "true"
    tok = r.findtext(NS + "NextContinuationToken") if trunc else None
    return keys, tok


def cell_of(key):
    m = CELL_RE.search(key.rsplit("/", 1)[-1].upper())
    return m.group(1) if m else None


def list_year(year):
    prefix = f"data/UK/DEFRA/LIDAR_{year}/copc/"
    tok, out = None, []
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if tok:
            q["continuation-token"] = tok
        with urllib.request.urlopen(
                BUCKET + "?" + urllib.parse.urlencode(q), timeout=120) as r:
            keys, tok = parse_list(r.read().decode())
        out += keys
        print(f"  [{year}] listed {len(out)} keys", end="\r", flush=True)
        if not tok:
            break
    print()
    return out


# ---- key resolution ------------------------------------------------------
def load_index(path):
    """epoch_index.csv -> {(cell, 'year'): (key, bytes)} keeping largest."""
    best = {}
    for r in csv.DictReader(open(path)):
        try:
            b = int(r.get("bytes", "0") or 0)
        except ValueError:
            b = 0
        cy = (r["cell"], str(r["year"]))
        if cy not in best or b > best[cy][1]:
            best[cy] = (r["key"], b)
    return best


def keys_from_pairs(path):
    """pairs_manifest.csv -> {(cell, 'curr_year'): curr_key}."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r.get("curr_key"):
            out[(r.get("cell"), str(r.get("curr_year")))] = r["curr_key"]
    return out


def resolve_keys(needed, index_path, pairs_path):
    """needed: set of (cell, 'year') -> {(cell,year): key}. AWS-backed."""
    res, how = {}, {}
    if index_path and os.path.exists(index_path):
        idx = load_index(index_path)
        for cy in needed:
            if cy in idx:
                res[cy] = idx[cy][0]; how[cy] = "index"
    if pairs_path and os.path.exists(pairs_path):
        pk = keys_from_pairs(pairs_path)
        for cy in needed:
            if cy not in res and cy in pk:
                res[cy] = pk[cy]; how[cy] = "pairs"
    missing = [cy for cy in needed if cy not in res]
    for y in sorted({cy[1] for cy in missing}):
        try:
            keys = list_year(y)
        except Exception as e:
            print(f"[16] live listing failed for {y}: {e}", file=sys.stderr)
            continue
        best = {}
        for k, b in keys:
            if not k.endswith((".laz", ".las")):
                continue
            c = cell_of(k)
            if c is None:
                continue
            if c not in best or b > best[c][1]:
                best[c] = (k, b)
        for cy in missing:
            if cy[1] == y and cy not in res and cy[0] in best:
                res[cy] = best[cy[0]][0]; how[cy] = "aws"
    return res, how


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain-manifest", required=True)
    ap.add_argument("--index", default="/root/uk_raw/epoch_index.csv")
    ap.add_argument("--pairs-manifest", default="/root/uk_raw/pairs_manifest.csv")
    ap.add_argument("--out-dir", default="/root/uk_raw/steepcoast")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--coast-km", type=float, default=1.0)
    ap.add_argument("--steep-deg", type=float, default=12.0)
    ap.add_argument("--raw-root", default="/root/uk_raw",
                    help="reuse COPCs here instead of re-downloading")
    ap.add_argument("--n-flat", type=int, default=6,
                    help="flat/gentle inland tiles to add as contrast")
    ap.add_argument("--n-steep-inland", type=int, default=6,
                    help="steep BUT inland tiles to add as contrast")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.terrain_manifest)))
    sc = select_steep_coastal(rows, a.coast_km, a.steep_deg, a.n)
    other = select_other(rows, a.coast_km, a.steep_deg,
                         a.n_flat, a.n_steep_inland, exclude=set(sc))
    cat = {t: "steep_coastal" for t in sc}
    for t, c in other:
        cat[t] = c
    tiles = sc + [t for t, _ in other]
    if not tiles:
        raise SystemExit("[16] nothing matched -- loosen --coast-km/"
                         "--steep-deg or raise --n-flat/--n-steep-inland")
    needed = {parse_cell_year(t) for t in tiles}
    print(f"[16] {len(tiles)} tiles ({len(sc)} steep-coastal + "
          f"{len(other)} other) across {len(needed)} cells")
    res, how = resolve_keys(needed, a.index, a.pairs_manifest)
    os.makedirs(a.out_dir, exist_ok=True)
    sel, fetch, used_local = [], {}, 0
    for tid in tiles:
        cy = parse_cell_year(tid)
        local = find_local_copc(a.raw_root, cy[0], cy[1])
        if local:
            copc = local
            used_local += 1
        elif cy in res:
            copc = os.path.join(a.out_dir, f"{cy[0]}_{cy[1]}.copc.laz")
            fetch[res[cy]] = copc
        else:
            print(f"[16] WARN no key/local COPC for cell {cy[0]} "
                  f"year {cy[1]}", file=sys.stderr)
            continue
        sel.append({"tile_id": tid, "cell": cy[0], "curr_year": cy[1],
                    "category": cat.get(tid, "?"), "copc": copc})
    print(f"[16] {used_local} tiles reuse existing COPCs under "
          f"{a.raw_root}; {len(fetch)} to fetch")
    for key, dest in fetch.items():
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"  have {os.path.basename(dest)}")
            continue
        print(f"  GET {key}")
        r = subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-",
                            "-o", dest, BUCKET + key])
        if r.returncode != 0:
            print(f"  [warn] failed: {key}", file=sys.stderr)
    json.dump(sel, open(os.path.join(a.out_dir, "selection.json"), "w"),
              indent=2)
    print(f"[16] wrote {a.out_dir}/selection.json ({len(sel)} tiles)")
    for s in sel:
        print(f"    {s['category']:14s} {s['tile_id']:32s} "
              f"<- {os.path.basename(s['copc'])}")
    print("next: python scripts/17_export_laz.py "
          "--config configs/defra_eadtm.yaml "
          "--ckpt /root/runs/e2e_dem_gf_eadtm/best.pt "
          f"--sel {a.out_dir}/selection.json "
          "--out-dir /root/steepcoast_laz --rule classifier")


if __name__ == "__main__":
    main()
