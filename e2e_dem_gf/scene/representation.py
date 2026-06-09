"""Encode an ALS tile as a multi-view, multimodal 2-D representation
(the input the recognition network consumes).

multimodal channels (per view):
  nDSM (height above ground), ground-surface shape, ground slope, surface
  roughness, log point-density. multi-view: the tile is rendered at several
  in-plane rotations so the classifier is orientation-robust and can fuse
  across views (Qin et al.'s feature- + decision-level fusion).

Scaling is deliberate: slope / nDSM / roughness / density use FIXED physical
ranges so absolute magnitude (the actual scene cue -- a mountain is steeper
than a fen) is preserved; only the gross ground-surface shape is per-tile
normalised. Rasterising to a fixed grid also normalises point density, which
helps the OpenGF->DEFRA density shift. Pure numpy/scipy, so the SAME function
serves OpenGF training tiles and DEFRA tiles.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter, sobel

CHANNELS = ["ndsm", "surf_shape", "slope_deg", "roughness", "log_density"]
NDSM_MAX, SLOPE_MAX, ROUGH_MAX, LOGD_MAX = 30.0, 45.0, 3.0, 6.0  # fixed scales


def _fill_nan(a):
    m = np.isnan(a)
    if m.all():
        return np.zeros_like(a)
    if not m.any():
        return a
    idx = distance_transform_edt(m, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def _norm01(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.zeros_like(a) if hi - lo < 1e-6 else np.clip((a - lo) / (hi - lo), 0, 1)


def _render_view(xy, z, is_ground, S, extent_m):
    ix = np.clip(((xy[:, 0] - xy[:, 0].min()) /
                  (np.ptp(xy[:, 0]) + 1e-6) * (S - 1)).astype(int), 0, S - 1)
    iy = np.clip(((xy[:, 1] - xy[:, 1].min()) /
                  (np.ptp(xy[:, 1]) + 1e-6) * (S - 1)).astype(int), 0, S - 1)
    cell = iy * S + ix
    dsm = np.full(S * S, -np.inf); np.maximum.at(dsm, cell, z)
    dtm = np.full(S * S, np.inf)
    if is_ground.any():
        np.minimum.at(dtm, cell[is_ground], z[is_ground])
    dsm[np.isinf(dsm)] = np.nan
    dtm[np.isinf(dtm)] = np.nan
    cnt = np.bincount(cell, minlength=S * S).astype(np.float32)
    dsm = _fill_nan(dsm).reshape(S, S)
    dtm = _fill_nan(dtm).reshape(S, S)
    ndsm = np.clip(dsm - dtm, 0, None)
    cell_m = max(extent_m / S, 1e-3)
    gx = sobel(dtm, axis=1) / (8 * cell_m)
    gy = sobel(dtm, axis=0) / (8 * cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    m = uniform_filter(ndsm, 5); m2 = uniform_filter(ndsm * ndsm, 5)
    rough = np.sqrt(np.clip(m2 - m * m, 0, None))
    logd = np.log1p(cnt).reshape(S, S)
    return np.stack([
        np.clip(ndsm / NDSM_MAX, 0, 1),       # nDSM (fixed scale)
        _norm01(dtm),                         # ground-surface shape (per-tile)
        np.clip(slope / SLOPE_MAX, 0, 1),     # slope (fixed scale)
        np.clip(rough / ROUGH_MAX, 0, 1),     # roughness (fixed scale)
        np.clip(logd / LOGD_MAX, 0, 1),       # log density (fixed scale)
    ], 0).astype(np.float32)


def build(xyz, is_ground, size=128, n_views=3):
    """xyz (N,3) tile-local; is_ground (N,) bool. Returns (V,C,size,size)."""
    xy = xyz[:, :2].astype(np.float64)
    z = xyz[:, 2].astype(np.float64); z = z - z.min()
    c = xy.mean(0)
    extent_m = float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1.0))
    views = []
    for v in range(n_views):
        a = np.deg2rad(v * 360.0 / n_views)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        xyr = (xy - c) @ R.T
        views.append(_render_view(xyr, z, is_ground, size, extent_m))
    return np.stack(views, 0).astype(np.float32)            # (V,C,S,S)
