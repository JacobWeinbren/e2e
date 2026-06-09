"""Download UK Environment Agency (DEFRA) LIDAR across MULTIPLE years from
the public open-lidar-data S3 bucket, capped at a total download budget
(default 200 GB), with geographic + temporal stratification.

Bucket (anonymous read, region eu-central-1):
    s3://open-lidar-data/data/UK/DEFRA/LIDAR_<year>/copc/<tile>.copc.laz
EPSG:27700. Densities ~0.85-4.38 pts/m^2 depending on year.
(adapted from the user's multi_kpconv/data/download_ea.py, which targeted
LIDAR_2022 only and a file-count target.)

Stratification:
  * FLOOR  : >= min_per_grid tiles from every OS 100 km grid pair present
  * SPREAD : interleave years so coverage is temporally diverse
  * CAP    : keep downloading until cumulative bytes >= max_gb, then stop
Listing per (year) is cached for a week under ~/.cache/e2e_dem_gf/.

Usage:
    python -m e2e_dem_gf.data.download_defra \
        --out /data/uk_raw --years 2016,2017,2019,2020,2021,2022 \
        --max_gb 200 --min_per_grid 20 --workers 24
"""
from __future__ import annotations
import argparse, random, re, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

S3_BUCKET = "open-lidar-data"
S3_REGION = "eu-central-1"
PREFIX = "data/UK/DEFRA/LIDAR_{year}/copc/"
_GRID_RE = re.compile(r"\b([A-Z]{2}\d{2,6}(?:[ns][ew])?)\b")
_CELL_RE = re.compile(r"([A-Z]{1,2}\d{2,4})_P_")  # CHANGES #57: OSGB cell token


def _client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", config=Config(
        signature_version=UNSIGNED, region_name=S3_REGION,
        max_pool_connections=64,
        retries={"max_attempts": 5, "mode": "standard"}))


def _grid_pair(key):
    name = Path(key).name
    if len(name) >= 3 and name[0].isupper() and name[1].isupper() and name[2].isdigit():
        return name[:2]
    m = _GRID_RE.search(name)
    return m.group(1)[:2] if m else None


def list_year(client, year, force=False):
    cache = Path.home() / ".cache" / "e2e_dem_gf" / f"defra_{year}.tsv"
    if not force and cache.exists() and (time.time() - cache.stat().st_mtime) < 7 * 86400:
        return [ln for ln in cache.read_text().splitlines() if ln]
    pref = PREFIX.format(year=year)
    keys, pg = [], client.get_paginator("list_objects_v2")
    for page in pg.paginate(Bucket=S3_BUCKET, Prefix=pref):
        for o in page.get("Contents", []):
            if o["Key"].endswith(".copc.laz"):
                keys.append(o["Key"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(keys))
    print(f"[s3] {year}: {len(keys):,} keys", flush=True)
    return keys


def plan(years, min_per_grid, seed=42, force=False, cells=None):
    """Build a stratified, year-interleaved key order. Returns list of keys."""
    client = _client()
    by_grid_year = defaultdict(lambda: defaultdict(list))
    for y in years:
        for k in list_year(client, y, force=force):
            if cells is not None:
                _cm = _CELL_RE.search(Path(k).name)
                if not _cm or _cm.group(1) not in cells:
                    continue
            g = _grid_pair(k)
            if g:
                by_grid_year[g][y].append(k)
    rng = random.Random(seed)
    # FLOOR per grid (interleave years), then SPREAD the remainder
    floor, rest = [], []
    for g, yd in sorted(by_grid_year.items()):
        for y in yd:
            rng.shuffle(yd[y])
        years_cyc = sorted(yd)
        taken = 0
        # round-robin across years for this grid
        idx = {y: 0 for y in years_cyc}
        order = []
        while any(idx[y] < len(yd[y]) for y in years_cyc):
            for y in years_cyc:
                if idx[y] < len(yd[y]):
                    order.append(yd[y][idx[y]]); idx[y] += 1
        floor += order[:min_per_grid]
        rest += order[min_per_grid:]
    rng.shuffle(rest)
    return floor + rest


def _dl_one(client, key, out_dir, ctr, lock):
    dst = out_dir / Path(key).name
    if dst.exists() and dst.stat().st_size > 0:
        with lock: ctr["skip"] += 1
        return 0
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        client.download_file(S3_BUCKET, key, str(tmp))
        tmp.rename(dst); sz = dst.stat().st_size
        with lock: ctr["ok"] += 1; ctr["bytes"] += sz
        return sz
    except Exception as e:
        with lock: ctr["fail"] += 1
        if tmp.exists():
            try: tmp.unlink()
            except OSError: pass
        print(f"[s3] FAIL {Path(key).name}: {type(e).__name__}", flush=True)
        return 0


def download(keys, out_dir, max_gb=200.0, workers=24, max_tiles=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    client = _client()
    ctr = dict(ok=0, skip=0, fail=0, bytes=0)
    lock = threading.Lock(); cap = max_gb * 1e9; t0 = time.time()
    cap_n = max_tiles if (max_tiles and max_tiles > 0) else len(keys)
    def _done():
        # stop as soon as EITHER the byte budget OR the tile-count target is met
        return ctr["bytes"] >= cap or (ctr["ok"] + ctr["skip"]) >= cap_n
    print(f"[s3] up to {min(len(keys), cap_n):,} tiles -> {out_dir}  "
          f"(cap {max_gb} GB / {cap_n:,} tiles, {workers} workers)", flush=True)
    # submit in waves so we can stop as soon as the byte cap is reached
    it = iter(keys); inflight = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in range(workers * 3):
            try: k = next(it)
            except StopIteration: break
            inflight[ex.submit(_dl_one, client, k, out_dir, ctr, lock)] = k
        while inflight:
            for fut in as_completed(list(inflight)):
                del inflight[fut]
                if not _done():
                    try:
                        k = next(it)
                        inflight[ex.submit(_dl_one, client, k, out_dir, ctr, lock)] = k
                    except StopIteration:
                        pass
                if ctr["ok"] % 50 == 0 or _done():
                    el = time.time() - t0
                    print(f"[s3] ok={ctr['ok']} skip={ctr['skip']} "
                          f"fail={ctr['fail']}  {ctr['bytes']/1e9:.1f} GB  "
                          f"{ctr['bytes']/max(el,1)/1e6:.0f} MB/s", flush=True)
                break
            if _done() and not inflight:
                break
            if _done():
                # let inflight finish but stop submitting (handled above)
                continue
    print(f"[s3] DONE {ctr['bytes']/1e9:.1f} GB  ok={ctr['ok']} "
          f"skip={ctr['skip']} fail={ctr['fail']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", default="2016,2017,2019,2020,2021,2022")
    ap.add_argument("--max_gb", type=float, default=200.0)
    ap.add_argument("--max_tiles", type=int, default=0,
                    help="stop after this many tiles (0 = no count cap; "
                         "whichever of --max_tiles / --max_gb is hit first wins)")
    ap.add_argument("--min_per_grid", type=int, default=20)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force_listing", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--cells_from", default="",
                    help="dir of cache tiles (or file of names): restrict "
                         "the plan to these OSGB cells so extra YEARS are "
                         "fetched for the SAME footprint (CHANGES #57)")
    a = ap.parse_args()
    years = [int(y) for y in a.years.split(",") if y.strip()]
    _cells = None
    if getattr(args, 'cells_from', ''):
        _src = Path(args.cells_from)
        _names = ([p.name for p in _src.iterdir()]
                  if _src.is_dir()
                  else _src.read_text().split())
        _cells = {mm.group(1) for n in _names
                  for mm in [_CELL_RE.search(n)] if mm}
        print(f"[plan] restricted to {len(_cells)} cells from {args.cells_from}", flush=True)
    keys = plan(years, a.min_per_grid, seed=a.seed, force=a.force_listing, cells=_cells)
    print(f"[plan] {len(keys):,} candidate tiles across years {years}")
    if a.max_tiles:
        print(f"[plan] target: up to {a.max_tiles:,} tiles "
              f"(or {a.max_gb} GB, whichever first)")
    if a.dry_run:
        for k in keys[:10]:
            print("  ", k)
        return
    download(keys, a.out, max_gb=a.max_gb, workers=a.workers, max_tiles=a.max_tiles)


if __name__ == "__main__":
    main()
