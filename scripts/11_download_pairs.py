#!/usr/bin/env python3
"""Select and download EA epoch PAIRS within a byte budget. CHANGES #57.

For every OSGB 1 km cell with >=2 indexed years, the pair is
(second-most-recent year, most-recent year) -- exactly the model's
contract: prior epoch (classified) + fresh epoch (to classify). Cells
are ranked: preferred cells first (eval continuity), then by number of
distinct years (more epochs = richer area), then name. Greedy until
--budget-gb. Downloads resume (curl -C -) and are size-verified.

Usage:
  python scripts/11_download_pairs.py \
      --index /root/uk_raw/epoch_index.csv --budget-gb 500 \
      --out-dir /root/uk_raw [--prefer-cells cells.txt] [--workers 4]
"""
import argparse, csv, os, subprocess, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

BUCKET = "https://open-lidar-data.s3.eu-central-1.amazonaws.com/"


def select_pairs(rows, budget_bytes, prefer=()):
    """rows: dicts with cell,year,key,bytes. -> list of pair dicts."""
    cells = defaultdict(dict)            # cell -> year -> (key, bytes)
    for r in rows:
        y = int(r["year"]); b = int(r["bytes"])
        cur = cells[r["cell"]].get(y)
        if cur is None or b > cur[1]:    # keep largest file per cell-year
            cells[r["cell"]][y] = (r["key"], b)
    prefer = {c.strip().upper() for c in prefer if c.strip()}
    cand = [c for c, ys in cells.items() if len(ys) >= 2]
    cand.sort(key=lambda c: (c not in prefer, -len(cells[c]), c))
    out, used = [], 0
    for c in cand:
        ys = sorted(cells[c])
        yc, yp = ys[-1], ys[-2]
        kp, bp = cells[c][yp]
        kc, bc = cells[c][yc]
        if used + bp + bc > budget_bytes:
            if c in prefer:              # always take preferred cells
                pass
            else:
                continue
        used += bp + bc
        out.append(dict(cell=c, prior_year=yp, curr_year=yc,
                        prior_key=kp, curr_key=kc,
                        prior_bytes=bp, curr_bytes=bc))
    return out, used


def fetch(key, size, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return True
    r = subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-",
                        "-o", dest, BUCKET + key])
    ok = r.returncode == 0 and os.path.getsize(dest) == size
    if not ok:
        print(f"[warn] failed/size-mismatch: {key}", file=sys.stderr)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget-gb", type=float, default=500.0)
    ap.add_argument("--prefer-cells", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.index)))
    prefer = (open(a.prefer_cells).read().splitlines()
              if a.prefer_cells else ())
    pairs, used = select_pairs(rows, a.budget_gb * 1e9, prefer)
    print(f"selected {len(pairs)} cell-pairs, {used / 1e9:.1f} GB")
    man = os.path.join(a.out_dir, "pairs_manifest.csv")
    os.makedirs(a.out_dir, exist_ok=True)
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys())
                           + ["prior_path", "curr_path"])
        w.writeheader()
        for p in pairs:
            p["prior_path"] = os.path.join(
                a.out_dir, str(p["prior_year"]),
                os.path.basename(p["prior_key"]))
            p["curr_path"] = os.path.join(
                a.out_dir, str(p["curr_year"]),
                os.path.basename(p["curr_key"]))
            w.writerow(p)
    jobs = []
    for p in pairs:
        jobs.append((p["prior_key"], p["prior_bytes"], p["prior_path"]))
        jobs.append((p["curr_key"], p["curr_bytes"], p["curr_path"]))
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for ok in ex.map(lambda j: fetch(*j), jobs):
            done += bool(ok)
            print(f"  {done}/{len(jobs)} files", end="\r", flush=True)
    print(f"\ndownloaded {done}/{len(jobs)}; manifest -> {man}")


if __name__ == "__main__":
    main()
