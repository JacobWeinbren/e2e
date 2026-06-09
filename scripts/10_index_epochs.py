#!/usr/bin/env python3
"""Index the flai open-lidar-data S3 bucket for EA LiDAR epochs.

Lists data/UK/DEFRA/LIDAR_{year}/copc/ for the requested years (public
bucket, anonymous ListObjectsV2 over HTTPS) and writes a CSV index:
cell,year,key,bytes -- where cell is the OSGB 1 km ref parsed from the
file name (e.g. SJ5278). CHANGES #57.

Usage:
  python scripts/10_index_epochs.py --years 2015-2023 \
      --out /root/uk_raw/epoch_index.csv
"""
import argparse, csv, os, re, sys, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

BUCKET = "https://open-lidar-data.s3.eu-central-1.amazonaws.com/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
CELL_RE = re.compile(r"([A-Z]{2}\d{4})")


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
        print(f"  [{year}] {len(out)} keys", end="\r", flush=True)
        if not tok:
            break
    print()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2015-2023")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    y0, y1 = (int(x) for x in a.years.split("-"))
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "year", "key", "bytes"])
        for y in range(y0, y1 + 1):
            try:
                keys = list_year(y)
            except Exception as e:           # year prefix may not exist
                print(f"[{y}] listing failed: {e}", file=sys.stderr)
                continue
            n = 0
            for k, b in keys:
                c = cell_of(k)
                if c and k.endswith((".laz", ".las")):
                    w.writerow([c, y, k, b]); n += 1
            print(f"[{y}] indexed {n} files")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
