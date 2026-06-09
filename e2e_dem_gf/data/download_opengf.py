"""Download OpenGF from a public Google Drive folder -- RESUMABLY + VERIFIABLY.

The folder's four sub-folders (Metropolis, SmallCity, Village, Mountain) ARE
the prime scene labels. Google Drive throttles anonymous bulk downloads, so we
list the folder once, fetch files one-by-one (skipping ones already on disk),
retry throttled files with backoff, and circuit-break when the quota is clearly
exhausted. With --verify, every LAZ is decompress-checked after downloading and
any corrupt/truncated file (e.g. a partial left by an earlier throttle) is
deleted and re-fetched -- this is what prevents a bad tile reaching training.

Usage:  python -m e2e_dem_gf.data.download_opengf --out /root/opengf --verify
"""
from __future__ import annotations
import argparse, os, re, sys, time
from pathlib import Path

DEFAULT_URL = ("https://drive.google.com/drive/folders/"
               "1u9OQ_tpBEfqD50UT0HXWqStmx3GKiGxg")
PRIME_FOLDERS = ("Metropolis", "SmallCity", "Village", "Mountain")
_PTS_EXT = {".laz", ".las", ".txt", ".xyz", ".csv", ".pts"}


def _list_folder(url, out, retries=3):
    import gdown
    for k in range(retries):
        try:
            return gdown.download_folder(url=url, output=str(out),
                                         skip_download=True, quiet=False,
                                         use_cookies=False)
        except Exception as e:
            wait = 10 * (k + 1)
            print(f"[opengf] folder listing failed ({type(e).__name__}); "
                  f"retry in {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit("[opengf] could not list the Drive folder (quota or "
                     "permissions). Wait a while and re-run.")


def _download_missing(files, a, gdown, FileURLRetrievalError):
    done = skipped = 0
    failed = []
    consec = 0
    for i, f in enumerate(files, 1):
        lp = Path(f.local_path)
        if lp.exists() and lp.stat().st_size > 0:
            skipped += 1
            continue
        lp.parent.mkdir(parents=True, exist_ok=True)
        ok = False
        for attempt in range(a.retries):
            try:
                gdown.download(id=f.id, output=str(lp), resume=True,
                               use_cookies=False, quiet=a.quiet)
                ok = True
                break
            except FileURLRetrievalError:
                wait = a.backoff * (2 ** attempt)
                print(f"[opengf] throttled on {lp.name}; retry "
                      f"{attempt+1}/{a.retries} in {wait:.0f}s", flush=True)
                time.sleep(wait)
            except Exception as e:
                print(f"[opengf] error on {lp.name}: {type(e).__name__}: {e}",
                      flush=True)
                time.sleep(2)
        if ok:
            done += 1; consec = 0
            time.sleep(a.sleep)
        else:
            failed.append(f.local_path); consec += 1
            if consec >= a.max_consecutive_fails:
                print(f"[opengf] {consec} files failed in a row -- Google Drive "
                      f"quota is likely exhausted. Stopping here.", flush=True)
                break
    return done, skipped, failed


def _verify_and_clean(files):
    """Decompress-check each LAZ/LAS; delete corrupt ones. Returns the bad list."""
    try:
        import laspy
    except Exception:
        print("[opengf] laspy not available; skipping --verify"); return []
    bad = []
    n = 0
    for f in files:
        lp = Path(f.local_path)
        if lp.suffix.lower() in (".laz", ".las") and lp.exists():
            n += 1
            try:
                laspy.read(str(lp))
            except Exception as e:
                print(f"[opengf] corrupt: {lp.name} ({type(e).__name__}) -> refetch",
                      flush=True)
                try:
                    lp.unlink()
                except OSError:
                    pass
                bad.append(f)
    print(f"[opengf] verified {n} LAZ/LAS files; {len(bad)} corrupt", flush=True)
    return bad


def _prime_counts(out):
    counts = {p: 0 for p in PRIME_FOLDERS}
    for f in Path(out).rglob("*"):
        if f.is_file() and f.suffix.lower() in _PTS_EXT:
            parts = {re.sub(r"[^a-z0-9]", "", s.lower()) for s in f.parts}
            hit = next((p for p in PRIME_FOLDERS if p.lower() in parts), None)
            if hit:
                counts[hit] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--backoff", type=float, default=10.0)
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--max_consecutive_fails", type=int, default=4)
    ap.add_argument("--verify", action="store_true",
                    help="decompress-check each LAZ and re-fetch corrupt files")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    try:
        import gdown
        from gdown.exceptions import FileURLRetrievalError
    except Exception:
        raise SystemExit("gdown is required:  pip install gdown")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"[opengf] listing folder -> {out}", flush=True)
    files = _list_folder(a.url, out, retries=a.retries)
    total = len(files)
    print(f"[opengf] {total} files in folder; downloading the missing ones",
          flush=True)
    done, skipped, failed = _download_missing(files, a, gdown, FileURLRetrievalError)

    if a.verify:
        bad = _verify_and_clean(files)
        if bad:
            print(f"[opengf] re-fetching {len(bad)} corrupt file(s)", flush=True)
            d2, s2, f2 = _download_missing(bad, a, gdown, FileURLRetrievalError)
            done += d2; failed = [x for x in failed if x not in
                                  {b.local_path for b in bad}] + f2

    counts = _prime_counts(out)
    print("\n[opengf] tiles on disk per prime scene:")
    for p in PRIME_FOLDERS:
        print(f"   {p:11s}: {counts[p]}")
    present = sum(1 for f in files
                  if Path(f.local_path).exists()
                  and Path(f.local_path).stat().st_size > 0)
    missing = total - present
    print(f"[opengf] {present}/{total} files present "
          f"({done} fetched this run, {skipped} already had).")
    if missing > 0:
        print(f"[opengf] {missing} file(s) still missing. Re-run this step "
              f"(it skips what you have); if Drive keeps throttling, wait a few "
              f"hours for the quota to reset, then re-run.")
        sys.exit(3)
    if sum(counts.values()) == 0:
        print("[opengf] WARNING: no point tiles found under the prime folders.")
        sys.exit(3)
    print("[opengf] complete.")


if __name__ == "__main__":
    main()
