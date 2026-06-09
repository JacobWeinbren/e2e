"""CHANGES #57: link each cache tile to its nearest EARLIER epoch.

Tile dirs are named like  TF2570_P_11757_20190620_20190620.copc__r0c1 .
Tiles sharing (OSGB cell, crop rXcY) across different survey dates are
the same ground seen in different years.  For every tile with an earlier
sibling we write  prev_dtm_full.npy  (a copy of the sibling's
gt_dem_full.npy, ABSOLUTE metres -- the loader applies its own zfloor)
and prev_meta.json.  Tiles without a sibling are skipped: the dataset
emits a zero/invalid sentinel and the classifier's temporal features are
masked, so single-epoch coverage degrades gracefully.
"""
import json
import re
import shutil
from pathlib import Path

_PAT = re.compile(r"^([A-Z]{1,2}\d{2,4})_P_\d+_(\d{8})_.*__(r\d+c\d+)$")


def parse_tile_id(name):
    m = _PAT.match(name)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)   # cell, yyyymmdd, crop


def pair_epochs(cache_root, write=True, overwrite=False):
    """Group tiles by (cell, crop); link nearest earlier date.

    Returns a report dict; when write=True also materialises
    prev_dtm_full.npy + prev_meta.json inside each linked tile dir.
    """
    root = Path(cache_root)
    groups = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        key = parse_tile_id(d.name)
        if key is None:
            continue
        cell, date, crop = key
        groups.setdefault((cell, crop), []).append((date, d))
    n_linked = n_single = n_skipped = 0
    pairs = []
    for (cell, crop), lst in groups.items():
        lst.sort(key=lambda t: t[0])
        if len(lst) == 1:
            n_single += 1
            continue
        for i in range(1, len(lst)):
            date, d = lst[i]
            pdate, pd = lst[i - 1]
            src = pd / "gt_dem_full.npy"
            if not src.exists():
                n_skipped += 1
                continue
            if write:
                dst = d / "prev_dtm_full.npy"
                if overwrite or not dst.exists():
                    shutil.copyfile(src, dst)
                (d / "prev_meta.json").write_text(json.dumps(
                    {"prev_tile": pd.name, "prev_date": pdate,
                     "date": date,
                     "dt_days": _days(pdate, date)}))
            n_linked += 1
            pairs.append((pd.name, d.name))
    return {"groups": len(groups), "linked": n_linked,
            "single_epoch": n_single, "skipped": n_skipped,
            "pairs": pairs}


def _days(a, b):
    from datetime import date
    da = date(int(a[:4]), int(a[4:6]), int(a[6:8]))
    db = date(int(b[:4]), int(b[4:6]), int(b[6:8]))
    return (db - da).days
