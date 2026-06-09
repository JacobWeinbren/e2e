#!/usr/bin/env python3
"""Probe the EA survey catalog API for ONE cell: try several request-body
shapes and print the server's status + raw reply for each. Use this to pin
down the exact body the API wants (the 400s mean it rejected our body) and to
see the real results[] structure so the parser/filter can be fixed.

    python scripts/22_probe.py TA1874
    python scripts/22_probe.py ST3529
"""
import json
import os
import sys
import urllib.error
import urllib.request
import importlib.util as ilu

HERE = os.path.dirname(os.path.abspath(__file__))
sp = ilu.spec_from_file_location("fd", os.path.join(HERE, "22_fetch_dtm.py"))
fd = ilu.module_from_spec(sp)
sp.loader.exec_module(fd)


def post(body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(fd.API, data=data, headers=fd.HEADERS,
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            txt = r.read().decode()
            return getattr(r, "status", 200), txt
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read().decode()
        except Exception:
            return e.code, "<no body>"
    except urllib.error.URLError as e:
        return "URLError", str(e.reason)


def main():
    cell = sys.argv[1] if len(sys.argv) > 1 else "TA1874"
    poly = fd.cell_polygon_4326(cell)
    geom = {"type": "Polygon", "coordinates": poly}
    print(f"cell={cell}  geometry(4326) first pt={poly[0][0]}")
    print(f"endpoint={fd.API}\n")
    variants = {
        "A_feature": {"type": "Feature", "properties": {}, "geometry": geom},
        "B_geometry_only": geom,
        "C_featurecollection": {"type": "FeatureCollection",
                                "features": [{"type": "Feature",
                                              "properties": {},
                                              "geometry": geom}]},
        "D_aoi_key": {"aoi": geom},
        "E_geometry_key": {"geometry": geom},
    }
    for name, body in variants.items():
        status, txt = post(body)
        head = txt[:1000].replace("\n", " ")
        print(f"===== {name}: HTTP {status}  (len {len(txt)}) =====")
        print(head)
        # if it parsed as JSON with results, show the first result's keys
        try:
            j = json.loads(txt)
            res = j.get("results") if isinstance(j, dict) else None
            if isinstance(res, list) and res:
                print(f"  -> results[0] keys: {sorted(res[0].keys())}")
                print(f"  -> results[0]: {json.dumps(res[0])[:400]}")
            elif isinstance(j, dict):
                print(f"  -> top-level keys: {sorted(j.keys())}")
        except Exception:
            pass
        print()

    # ---- download probe: dspui, both paths, no-redirect, show bodies ----
    print("##### DOWNLOAD probe (key=dspui) #####")
    _, txt = post(geom)
    try:
        res = json.loads(txt).get("results", [])
    except Exception:
        res = []
    uri = next((r["uri"] for r in res
                if "dtm" in str(r.get("product", {})).lower()
                and "dsm" not in str(r.get("product", {})).lower()
                and str((r.get("resolution") or {}).get("id")) == "1"),
               res[0]["uri"] if res else None)
    if not uri:
        print("no uri"); return
    api_uri = uri.replace("environment.data.gov.uk/tiles/",
                          "environment.data.gov.uk/backend/catalog/api/tiles/")
    key = "dspui"
    H = {"Accept": "*/*", "Origin": "https://environment.data.gov.uk",
         "Referer": "https://environment.data.gov.uk/survey",
         "Cookie": "defra-cookie-banner-dismissed=true",
         "User-Agent": "Mozilla/5.0 (e2e_dem_gf)",
         "Ocp-Apim-Subscription-Key": key}
    class _NR(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(_NR)
    cand = {
        "1_tiles?key": uri + "?subscription-key=" + key,
        "2_API?key": api_uri + "?subscription-key=" + key,
        "3_tiles(headeronly)": uri,
        "4_API(headeronly)": api_uri,
    }
    print(f"uri={uri}")
    for name, url in cand.items():
        try:
            req = urllib.request.Request(url, headers=H)
            with opener.open(req, timeout=90) as r:
                data = r.read()
                ct = r.headers.get("Content-Type", "")
            tag = "FILE" if (data[:2] == b"PK"
                             or data[:4] in (b"II*\x00", b"MM\x00*")) else ""
            print(f"  {name}: HTTP {getattr(r, 'status', 200)} ct={ct} "
                  f"len={len(data)} first={data[:8].hex()} {tag}")
        except urllib.error.HTTPError as e:
            loc = e.headers.get("Location", "") if e.headers else ""
            body = ""
            try:
                body = e.read().decode()[:140]
            except Exception:
                pass
            print(f"  {name}: HTTP {e.code} Location={loc} body={body}")
        except urllib.error.URLError as e:
            print(f"  {name}: {e.reason}")


if __name__ == "__main__":
    main()
