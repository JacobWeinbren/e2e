"""OpenGF scene-label utilities (4 prime / 9 sub) + label loading.

OpenGF organises its 160 training tiles into nine scene types (S1-S9), which
group into four prime scenes. Provide the per-tile labels either as a CSV
(tile_id,scene) or via folder/filename discovery; we cannot guess your local
layout, so a CSV is the reliable path.
"""
from __future__ import annotations
import csv, re
from pathlib import Path

SUB9 = {1: "S1 metropolis/large-roofs", 2: "S2 metropolis/dense-roofs",
        3: "S3 city/flat", 4: "S4 city/undulating", 5: "S5 city/rugged",
        6: "S6 village/scattered", 7: "S7 mountain/gentle+dense-veg",
        8: "S8 mountain/steep+sparse-veg", 9: "S9 mountain/steep+dense-veg"}
PRIME4 = {1: "Metropolis", 2: "Small City", 3: "Village", 4: "Mountain"}
SUB_TO_PRIME = {1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 4, 8: 4, 9: 4}


def to_prime(s9: int) -> int:
    return SUB_TO_PRIME[int(s9)]


def class_names(num_classes: int):
    return PRIME4 if num_classes == 4 else SUB9


def load_label_csv(path, num_classes=4):
    """CSV rows: tile_id,scene  (scene is 1..9 or 1..4). Returns {tile_id:int}."""
    out = {}
    for r in csv.DictReader(open(path)):
        s = int(r["scene"])
        if num_classes == 4 and s > 4:
            s = to_prime(s)
        out[r["tile_id"]] = s
    return out


def discover_from_layout(root, num_classes=4):
    """Best-effort: infer S1..S9 from a token like 'S3' in the path/filename
    (e.g. tiles in subfolders S1/.. or names like *_S3_*). Returns {stem:int}."""
    out = {}
    pat = re.compile(r"(?:^|[^A-Za-z])S([1-9])(?:[^0-9]|$)")
    for p in Path(root).rglob("*.la[sz]"):
        m = pat.search(str(p))
        if m:
            s = int(m.group(1))
            out[p.stem] = to_prime(s) if num_classes == 4 else s
    return out


# Prime sub-folder name (normalised) -> prime class id (matches PRIME4).
PRIME_FOLDER = {"metropolis": 1, "smallcity": 2, "village": 3, "mountain": 4}


def prime_of_path(path):
    """Return prime class 1..4 if any prime-folder name is in the path, else None.
    Handles 'SmallCity', 'Small City', 'small_city', etc."""
    from pathlib import Path
    parts = {re.sub(r"[^a-z0-9]", "", s.lower()) for s in Path(path).parts}
    for token, cid in PRIME_FOLDER.items():
        if token in parts:
            return cid
    return None


def discover_from_prime_folders(root):
    """{stem: prime_class} from the Metropolis/SmallCity/Village/Mountain layout."""
    from pathlib import Path
    exts = {".laz", ".las", ".txt", ".xyz", ".csv", ".pts"}
    out = {}
    for p in Path(root).rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            cid = prime_of_path(p)
            if cid:
                out[p.stem] = cid
    return out
