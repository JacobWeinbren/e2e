#!/usr/bin/env python3
"""Download EA bare-earth DTM GeoTIFFs (the reliable 'custom
TINs') for cells and years, via the Environment Agency survey catalog API
(CHANGES #64). Rasters are written PER YEAR so the temporal pair gets each
year's reliable EA surface:  <out-dir>/<year>/{dtm,dsm}/*.tif

EA class-2 point classification is unreliable on complex terrain; the published
Composite / National-LiDAR-Programme DTM is QC'd, so it is the GT bare-earth
(sample_external_dtm). The raw point cloud (11_download_pairs) is still needed
for the depth-map input, the intensity + return-count radiometry channels, and
the final per-point classification.

    # pairs: fetch both years' DTM+DSM, coverage following the downloaded COPCs
    python scripts/22_fetch_dtm.py --from-copc-dir /root/uk_raw \\
        --out-dir /root/uk_dtm --years 2022 2021 \\
        --products "LIDAR Composite DTM"
"""
import argparse
import csv
import glob
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile

API = ("https://environment.data.gov.uk/backend/catalog/api/tiles/"
       "collections/survey/search")
HEADERS = {"Accept": "*/*", "Content-Type": "application/geo+json",
           "Origin": "https://environment.data.gov.uk",
           "Referer": "https://environment.data.gov.uk/survey",
           "Cookie": "defra-cookie-banner-dismissed=true"}
GET_HEADERS = {"Accept": "*/*",
               "Origin": "https://environment.data.gov.uk",
               "Referer": "https://environment.data.gov.uk/survey",
               "Cookie": "defra-cookie-banner-dismissed=true",
               "User-Agent": "Mozilla/5.0 (e2e_dem_gf)"}

VERBOSE = False
TIMEOUT = 120
_GL = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
_CELL = re.compile(r"([A-Z]{2}\d{4})")


def osgb_en(ref):
    a, b = _GL.index(ref[0]), _GL.index(ref[1])
    e = (a % 5) * 500000 - 1000000 + (b % 5) * 100000
    n = (4 - a // 5) * 500000 - 500000 + (4 - b // 5) * 100000
    return e + int(ref[2:4]) * 1000, n + int(ref[4:6]) * 1000


def cells_from_names(names):
    out = set()
    for nm in names:
        m = _CELL.search(os.path.basename(str(nm)).upper())
        if m:
            out.add(m.group(1))
    return out


def product_subdir(product):
    p = (product or "").lower()
    if "dsm" in p:
        return "dsm"
    if "dtm" in p:
        return "dtm"
    return re.sub(r"[^a-z0-9]+", "_", p).strip("_") or "other"


def year_tag(rec):
    m = re.search(r"\d{4}", rec.get("year") or "")
    return m.group(0) if m else "unknown"


def _wgs84(e, n):
    import pyproj
    tr = pyproj.Transformer.from_crs(27700, 4326, always_xy=True)
    return tr.transform(e, n)


def cell_polygon_4326(cell, buffer_m=60.0):
    e, n = osgb_en(cell)
    c = [(e - buffer_m, n - buffer_m), (e + 1000 + buffer_m, n - buffer_m),
         (e + 1000 + buffer_m, n + 1000 + buffer_m),
         (e - buffer_m, n + 1000 + buffer_m), (e - buffer_m, n - buffer_m)]
    return [[list(_wgs84(x, y)) for (x, y) in c]]


def search_aoi(poly, retries=6, backoff=3.0):
    """POST the AOI; retry with exponential backoff on throttle/5xx.
    A burst of 400s after a long success run is rate-limiting, not a
    malformed body, so 400/408/409/425/429/5xx are treated as retryable."""
    body = json.dumps({"type": "Polygon",
                       "coordinates": poly}).encode()   # bare geometry
    last_code, last_detail = None, ""
    for attempt in range(retries):
        req = urllib.request.Request(API, data=body, headers=HEADERS,
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            last_code = e.code
            try:
                last_detail = e.read().decode()[:200]
            except Exception:
                last_detail = ""
            if e.code in (400, 408, 409, 425, 429, 500, 502, 503, 504):
                time.sleep(backoff * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {last_detail}") from e
        except urllib.error.URLError as e:
            last_code, last_detail = "URLError", str(e.reason)[:200]
            time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"exhausted {retries} retries "
                       f"(last {last_code}: {last_detail})")


def _field(rec, key, sub):
    v = rec.get(key)
    return v.get(sub) if isinstance(v, dict) else v


def iter_results(resp):
    res = resp.get("results", resp) if isinstance(resp, dict) else resp
    for r in (res or []):
        uri = r.get("uri") or r.get("url")
        if not uri:
            continue
        yield {"product": str(_field(r, "product", "label")),
               "year": str(_field(r, "year", "label")),
               "resolution": str(_field(r, "resolution", "id")),
               "label": r.get("label"), "uri": uri}


def want_dtm(rec, products, resolution, years):
    """Accept any DTM product (composite / National LiDAR Programme /
    Time Stamped), excluding DSM, filtered by resolution + year."""
    lab = (rec["product"] or "")
    low = lab.lower()
    if "dsm" in low or "surface" in low or "first return" in low:
        return False
    if products and not any(s.lower() in low for s in products):
        return False
    if resolution is not None and str(rec["resolution"]) != str(resolution):
        return False
    if years and not any(str(y) in (rec["year"] or "") for y in years):
        return False
    return True


def want(rec, product, resolution, years):
    if product and product.lower() not in (rec["product"] or "").lower():
        return False
    if resolution is not None and str(rec["resolution"]) != str(resolution):
        return False
    if years and not any(str(y) in (rec["year"] or "") for y in years):
        return False
    return True


def _looks_binary(data, ctype):
    ctype = (ctype or "").lower()
    return (data[:2] == b"PK" or data[:4] in (b"II*\x00", b"MM\x00*")
            or "zip" in ctype or "tiff" in ctype or "tif" in ctype
            or "octet-stream" in ctype)


def _stream_read(r, label=""):
    """Read an HTTP response in chunks, drawing a live progress bar on stderr.

    Handles chunked transfer (no Content-Length) by showing bytes + rate; shows
    a percentage bar when Content-Length is known. Returns the full body bytes.
    """
    try:
        total = int(r.headers.get("Content-Length", 0) or 0)
    except Exception:
        total = 0
    out, got = [], 0
    t0 = last = time.time()
    while True:
        chunk = r.read(262144)          # 256 KB
        if not chunk:
            break
        out.append(chunk)
        got += len(chunk)
        now = time.time()
        if now - last >= 0.25:
            last = now
            rate = got / max(now - t0, 1e-6) / 1e6
            if total:
                pct = 100.0 * got / total
                n = int(26 * got / total)
                bar = "#" * n + "." * (26 - n)
                msg = (f"\r    [{label}] [{bar}] "
                       f"{got/1e6:6.1f}/{total/1e6:.1f}MB {pct:4.0f}% "
                       f"{rate:5.1f}MB/s   ")
            else:
                spin = "|/-\\"[int(now * 4) % 4]
                msg = (f"\r    [{label}] {spin} "
                       f"{got/1e6:7.1f}MB  {rate:5.1f}MB/s   ")
            sys.stderr.write(msg)
            sys.stderr.flush()
    dt = time.time() - t0
    sys.stderr.write(f"\r    [{label}] done {got/1e6:7.1f}MB in {dt:5.1f}s "
                     f"({got/1e6/max(dt, 1e-6):.1f}MB/s)            \n")
    sys.stderr.flush()
    return b"".join(out)


def fetch_bytes(uri, api_key=None, label=""):
    if not label:
        label = uri.rstrip("/").split("/")[-1].split("?")[0]
    """GET a tile payload, trying browser headers + the public key as
    query param and/or APIM header, until one returns real binary."""
    if api_key:
        api_uri = uri.replace(
            "environment.data.gov.uk/tiles/",
            "environment.data.gov.uk/backend/catalog/api/tiles/")
        # gblidar downloads via a *bare* curl GET of uri?subscription-key=KEY
        # (no Origin/Referer/Cookie, no Ocp-Apim header). Those browser
        # headers route the request to the SPA 404 instead of the data
        # backend, so lead with the bare request; fall back to browser
        # headers and the /backend/catalog/api/ path only if it fails.
        bare = {"Accept": "*/*", "Accept-Language": "en-US,en;q=0.9",
                "User-Agent": "gblidar-py/1.0 (libcurl)"}
        browser = {**GET_HEADERS, "Ocp-Apim-Subscription-Key": api_key}
        last = ""
        for base in (uri, api_uri):
            url = base + ("&" if "?" in base else "?") \
                + "subscription-key=" + api_key
            for hdrs in (bare, browser):
                for attempt in range(2):
                    try:
                        if VERBOSE:
                            print(f"      GET {url[:96]}", flush=True)
                        req = urllib.request.Request(url, headers=hdrs)
                        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                            ctype = r.headers.get("Content-Type", "")
                            ok = _looks_binary(b"", ctype) or \
                                "zip" in ctype.lower() or "tiff" in ctype.lower()
                            # stream with a progress bar when it is the file;
                            # otherwise read plainly (small html error body)
                            if ok or "chunked" in str(
                                    r.headers.get("Transfer-Encoding", "")).lower():
                                data = _stream_read(r, label)
                            else:
                                data = r.read()
                        if _looks_binary(data, ctype):
                            return data
                        last = f"{url[:80]} ct={ctype} len={len(data)}"
                        break
                    except urllib.error.HTTPError as e:
                        detail = ""
                        try:
                            detail = e.read().decode()[:90]
                        except Exception:
                            pass
                        last = f"{url[:80]} HTTP {e.code} {detail[:45]}"
                        if e.code in (408, 429, 500, 502, 503, 504):
                            time.sleep(3 * (attempt + 1)); continue
                        break
                    except urllib.error.URLError as e:
                        last = f"{url[:80]} {e.reason}"
                        time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"download failed ({last})")
    keyq = ("&" if "?" in uri else "?") + "subscription-key=public"
    attempts = [
        (uri + keyq, dict(GET_HEADERS)),
        (uri + keyq, {**GET_HEADERS,
                      "Ocp-Apim-Subscription-Key": "public"}),
        (uri, {**GET_HEADERS, "Ocp-Apim-Subscription-Key": "public"}),
        (uri + ".zip" + keyq, dict(GET_HEADERS)),
    ]
    last = ""
    for url, hdrs in attempts:
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=900) as r:
                data = r.read()
                ctype = r.headers.get("Content-Type", "")
            if _looks_binary(data, ctype):
                return data
            last = f"{url[:70]} ctype={ctype} len={len(data)}"
        except urllib.error.HTTPError as e:
            last = f"{url[:70]} HTTP {e.code}"
        except urllib.error.URLError as e:
            last = f"{url[:70]} {e.reason}"
    raise RuntimeError(f"download failed ({last})")


def download_zip(uri, dest_dir, api_key=None, label=""):
    os.makedirs(dest_dir, exist_ok=True)
    data = fetch_bytes(uri, api_key=api_key, label=label)
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        names = [n for n in z.namelist()
                 if n.lower().endswith((".tif", ".tiff", ".asc"))]
        z.extractall(dest_dir)
        return names
    except zipfile.BadZipFile:
        base = os.path.basename(uri.split("?")[0].rstrip("/")) or "dtm"
        fn = os.path.join(dest_dir, base + ".tif")
        with open(fn, "wb") as f:
            f.write(data)
        return [os.path.basename(fn)]


def gather_cells(a):
    # preserve first-seen order so a relief-sorted manifest downloads
    # steepest-tile-first (robust to a `timeout`-bounded run).
    order, seen = [], set()

    def add(c):
        if c and c not in seen and re.fullmatch(r"[A-Z]{2}\d{4}", c):
            seen.add(c)
            order.append(c)

    for c in (a.cells or []):
        add(c)
    if a.sel:
        for s in json.load(open(a.sel)):
            add(s["cell"] if isinstance(s, dict) else s)
    if a.from_manifest:
        for r in csv.DictReader(open(a.from_manifest)):
            tid = r.get("tile_id") or r.get("cell") or ""
            add(tid.split("_")[0] if tid else "")
    if a.from_copc_dir:
        names = []
        for pat in ("*.copc.laz", "*.laz", "*.las"):
            names += glob.glob(os.path.join(a.from_copc_dir, "**", pat),
                               recursive=True)
        for c in sorted(cells_from_names(names)):
            add(c)
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel")
    ap.add_argument("--cells", nargs="*")
    ap.add_argument("--from-manifest")
    ap.add_argument("--from-copc-dir",
                    help="derive cells from downloaded COPC filenames")
    ap.add_argument("--out-dir", default="/root/uk_dtm")
    ap.add_argument("--products", nargs="*", default=["DTM"],
                    help="substrings of acceptable DTM product labels"
                         " (default any DTM: composite/NLP/time-stamped)")
    ap.add_argument("--api-key",
                    default=os.environ.get("DEFRA_API_KEY", "dspui"),
                    help="Ocp-Apim-Subscription-Key from the portal "
                         "(DevTools > Network > a tiles/... request). "
                         "Defaults to the portal key 'dspui'.")
    ap.add_argument("--resolution", default="1")
    ap.add_argument("--years", nargs="*", default=[])
    ap.add_argument("--sleep", type=float, default=0.4,
                    help="seconds between cells (be gentle)")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--no-resume", dest="resume",
                    action="store_false",
                    help="ignore the on-disk done-list")
    ap.add_argument("--verbose", action="store_true",
                    help="print each download URL + result")
    ap.add_argument("--timeout", type=int, default=120,
                    help="per-request timeout seconds (default 120)")
    a = ap.parse_args()
    global VERBOSE, TIMEOUT
    VERBOSE = a.verbose
    TIMEOUT = a.timeout
    cells = gather_cells(a)
    if not a.api_key:
        raise SystemExit("[22] need --api-key (Ocp-Apim-Subscription-Key "
                         "from the portal DevTools) or env DEFRA_API_KEY")
    if not cells:
        raise SystemExit("[22] no cells "
                         "(--from-copc-dir / --sel / --cells / --from-manifest)")
    os.makedirs(a.out_dir, exist_ok=True)
    done_path = os.path.join(a.out_dir, "_done_cells.v2.txt")
    done = set(open(done_path).read().split()) \
        if (a.resume and os.path.exists(done_path)) else set()
    todo = [c for c in cells if c not in done]
    print(f"[22] {len(cells)} cells ({len(done)} already done, "
          f"{len(todo)} to fetch); products={a.products}; "
          f"res={a.resolution}; years={a.years or 'all'}")
    seen, got = set(), {}
    for ci, cell in enumerate(todo, 1):
        try:
            poly = cell_polygon_4326(cell)
        except Exception as e:
            print(f"  {cell}: pyproj needed ({e})", file=sys.stderr); continue
        try:
            resp = search_aoi(poly, retries=a.retries)
        except Exception as e:
            print(f"  {cell}: API error {e}", file=sys.stderr)
            continue   # NOT marked done -> retried on next run
        cell_ok = True
        for rec in iter_results(resp):
            if not want_dtm(rec, a.products, a.resolution, a.years):
                continue
            if rec["uri"] in seen:
                continue
            seen.add(rec["uri"])
            dest = os.path.join(a.out_dir, year_tag(rec), "dtm")
            try:
                names = download_zip(rec["uri"], dest, api_key=a.api_key,
                                     label=rec["label"])
                key = f"{year_tag(rec)}/dtm"
                got[key] = got.get(key, 0) + len(names)
            except Exception as e:
                print(f"    [warn] {rec['label']}: {e}", file=sys.stderr)
                cell_ok = False
        if a.resume and cell_ok:
            with open(done_path, "a") as f:
                f.write(cell + "\n")
        if a.sleep:
            time.sleep(a.sleep)
        if ci % 25 == 0 or ci == len(todo):
            print(f"  [{ci}/{len(todo)}] "
                  + " ".join(f"{k}={v}" for k, v in sorted(got.items())),
                  flush=True)
    print(f"[22] rasters: {got}  -> {a.out_dir}")
    print("[22] prep uses per-year dirs: "
          "12_prep_pairs --gt-dtm-root " + a.out_dir)


if __name__ == "__main__":
    main()
