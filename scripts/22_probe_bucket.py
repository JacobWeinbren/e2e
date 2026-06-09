#!/usr/bin/env python3
"""List the public open-lidar-data S3 bucket (anonymous, like the COPC
download) to discover which DEFRA LiDAR product folders exist for a year
(copc / dtm / dsm / ...). If DTM rasters are here, we fetch them auth-free
instead of fighting the EA survey API's download auth.

    python scripts/22_probe_bucket.py 2022
"""
import sys

import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "open-lidar-data"
REGION = "eu-central-1"


def client():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED,
                                             region_name=REGION,
                                             max_pool_connections=16))


def prefixes(c, prefix):
    pg = c.get_paginator("list_objects_v2")
    subs = set()
    for page in pg.paginate(Bucket=BUCKET, Prefix=prefix, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            subs.add(cp["Prefix"])
    return sorted(subs)


def sample(c, prefix, n=5):
    pg = c.get_paginator("list_objects_v2")
    out = []
    for page in pg.paginate(Bucket=BUCKET, Prefix=prefix):
        for o in page.get("Contents", []):
            out.append((o["Key"], o["Size"]))
            if len(out) >= n:
                return out
    return out


def main():
    year = sys.argv[1] if len(sys.argv) > 1 else "2022"
    c = client()
    print(f"== folders under data/UK/DEFRA/ ==")
    for s in prefixes(c, "data/UK/DEFRA/")[:50]:
        print("  ", s)
    base = f"data/UK/DEFRA/LIDAR_{year}/"
    print(f"\n== folders under {base} ==")
    subs = prefixes(c, base)
    for s in subs:
        print("  ", s)
    # sample anything dtm/dsm-like
    for s in subs:
        if "dtm" in s.lower() or "dsm" in s.lower():
            print(f"\n== sample keys under {s} ==")
            for k, sz in sample(c, s):
                print(f"  {k}  ({sz / 1e6:.2f} MB)")
    # explicit guesses
    for guess in (f"data/UK/DEFRA/LIDAR_{year}/dtm/",
                  f"data/UK/DEFRA/LIDAR_{year}/DTM/",
                  f"data/UK/DEFRA/LIDAR_COMPOSITE_DTM_{year}/",
                  f"data/UK/DEFRA/LIDAR_{year}/dtm_1m/"):
        ks = sample(c, guess, 3)
        print(f"\n== guess {guess}: {'FOUND' if ks else 'empty'} ==")
        for k, sz in ks:
            print(f"  {k}  ({sz / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
