"""Read COPC / LAZ tiles with laspy (lazrs backend).

The open-lidar-data DEFRA tiles are COPC LAZ. laspy reads both .copc.laz
and plain .laz. For very large COPC files you can do windowed spatial
queries via laspy.CopcReader; here we read whole tiles (each ~500 m) which
fits comfortably in 96 GB. ASPRS classification is returned alongside xyz.
Install: pip install "laspy[lazrs]".
"""
from __future__ import annotations
import numpy as np


def read_laz(path, with_classification=True, with_flags=False, with_radiometry=False):
    """Return (xyz float64 (N,3), classification uint8 (N,) or None[, flags][, radiometry]).

    If ``with_flags`` is True, also returns a dict with boolean arrays
    ``withheld`` and ``overlap`` when the point format exposes them (LAS 1.4
    PDRF >= 6 carries these as classification-flag bits; older formats pack
    them into the high bits of the classification byte). Missing flags come
    back as all-False so callers can rely on the keys existing.

    If ``with_radiometry`` is True, also returns a dict with ``intensity``
    (uint16) and ``number_of_returns`` (uint8) per point -- the features the
    radiometry-aware ground filter uses to tell solid rock (single return) from
    vegetation (penetrable, multi-return). Order of optional returns: flags
    then radiometry.
    """
    import laspy
    las = laspy.read(str(path))
    xyz = np.c_[np.asarray(las.x), np.asarray(las.y),
                np.asarray(las.z)].astype(np.float64)
    cls = None
    if with_classification and hasattr(las, "classification"):
        cls = np.asarray(las.classification).astype(np.uint8)
    extra = []
    if with_flags:
        n = len(xyz)
        flags = {"withheld": np.zeros(n, bool), "overlap": np.zeros(n, bool)}
        for key in ("withheld", "overlap"):
            try:                                   # LAS 1.4 PDRF>=6: dedicated bits
                flags[key] = np.asarray(getattr(las, key)).astype(bool)
            except Exception:
                pass
        extra.append(flags)
    if with_radiometry:
        n = len(xyz)
        rad = {"intensity": np.zeros(n, np.uint16),
               "number_of_returns": np.ones(n, np.uint8)}
        try:
            rad["intensity"] = np.asarray(las.intensity).astype(np.uint16)
        except Exception:
            pass
        for attr in ("number_of_returns", "num_returns"):
            try:
                rad["number_of_returns"] = np.asarray(getattr(las, attr)).astype(np.uint8)
                break
            except Exception:
                pass
        extra.append(rad)
    if not extra:
        return xyz, cls
    return (xyz, cls, *extra)


# ASPRS noise classes that MUST be removed before the upward-perspective
# projection: a single sub-ground low-noise return becomes the per-pixel max
# of the flipped envelope -> a deep spurious pit in the depth map (and hence a
# corrupted GT-DEM region). 7 = low point (noise), 18 = high noise.
NOISE_CLASSES = (7, 18)


def clean_mask(cls, flags=None, drop_noise=False, drop_withheld=False,
               drop_overlap=False, extra_drop=()):
    """Boolean keep-mask over a point cloud given ASPRS class codes (+optional
    flag dict from ``read_laz(..., with_flags=True)``).

    POLICY: by default this is a no-op (keeps every point). We do NOT strip
    noise (class 7/18) before projection -- noise is left in the cloud and the
    ground-filter step labels it non-ground naturally, since a noise return
    sits far from the generated DEM and so fails |z - DEM| < theta. Training
    the generator against a clean GT (TIN / EA DTM) additionally teaches it to
    *ignore* such returns when forming the surface, so an in-cloud noise point
    does not have to become a DEM artefact. All drops below are therefore
    opt-in (the EA-specific overrides on the preprocess CLI), not defaults."""
    cls = np.asarray(cls)
    keep = np.ones(len(cls), bool)
    drop = set(extra_drop)
    if drop_noise:
        drop |= set(NOISE_CLASSES)
    if drop:
        keep &= ~np.isin(cls, np.asarray(sorted(drop)))
    if flags is not None:
        if drop_withheld:
            keep &= ~flags.get("withheld", np.zeros(len(cls), bool))
        if drop_overlap:
            keep &= ~flags.get("overlap", np.zeros(len(cls), bool))
    return keep


def read_copc_window(path, bounds_xy):
    """Windowed COPC read for a query box bounds_xy=(xmin,ymin,xmax,ymax).
    Falls back to full read + crop if CopcReader is unavailable."""
    import laspy
    xmin, ymin, xmax, ymax = bounds_xy
    try:
        from laspy.copc import Bounds
        with laspy.copc.CopcReader.open(str(path)) as r:
            pts = r.query(Bounds(xmin, ymin, xmax, ymax))
        xyz = np.c_[pts.x, pts.y, pts.z].astype(np.float64)
        cls = np.asarray(pts.classification).astype(np.uint8) \
            if hasattr(pts, "classification") else None
        return xyz, cls
    except Exception:
        xyz, cls = read_laz(path)
        m = ((xyz[:, 0] >= xmin) & (xyz[:, 0] <= xmax) &
             (xyz[:, 1] >= ymin) & (xyz[:, 1] <= ymax))
        return xyz[m], (cls[m] if cls is not None else None)


def read_points_any(path, with_classification=True):
    """Read xyz (+classification) from .las/.laz (laspy) or ASCII
    .txt/.xyz/.csv/.pts (columns: x y z [class]). Returns (xyz, cls|None)."""
    from pathlib import Path
    ext = Path(path).suffix.lower()
    if ext in {".las", ".laz"}:
        return read_laz(path, with_classification)
    if ext in {".txt", ".xyz", ".csv", ".pts"}:
        delim = "," if ext == ".csv" else None
        arr = np.loadtxt(str(path), delimiter=delim)
        if arr.ndim == 1:
            arr = arr[None, :]
        xyz = arr[:, :3].astype(np.float64)
        cls = (arr[:, 3].astype(np.uint8)
               if (with_classification and arr.shape[1] >= 4) else None)
        return xyz, cls
    raise ValueError(f"Unsupported point format {ext!r} for {path}. "
                     f"Convert to .laz/.las or ASCII xyz[+class].")
