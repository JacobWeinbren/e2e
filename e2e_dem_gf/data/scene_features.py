"""Per-tile terrain + land-cover features used to bin a tile into one of
the nine OpenGF scene categories (S1-S9).

Primary path uses ASPRS class codes (2=ground, 3/4/5=veg, 6=building) when
the tile is meaningfully classified. Fallback (sparse classification):
derive a normalised height nDSM = z - ground_TIN(z), then label tall +
locally-planar clusters as building and tall + rough as vegetation."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import label as cc_label
from ..utils.steepness import compute_scene_steepness


def _slope_roughness(ground_xyz, cell=10.0):
    """median slope (deg) and slope roughness (std of cell slopes, deg)."""
    med, info = compute_scene_steepness(ground_xyz[:, :3],
                                        np.ones(len(ground_xyz), int),
                                        cell_size=cell, ground_label=1)
    if not np.isfinite(med):
        return float("nan"), float("nan")
    rough = (info.get("p75", med) - info.get("p25", med))   # IQR of slopes
    return med, float(rough)


def _grid_index(xy, origin, px, H, W):
    c = np.clip(((xy[:, 0] - origin[0]) / px).astype(int), 0, W - 1)
    r = np.clip(((xy[:, 1] - origin[1]) / px).astype(int), 0, H - 1)
    return r, c


def compute_features(xyz, cls, origin, pixel_size, H, W,
                     ndsm_build_h=2.5, ndsm_veg_h=0.5, dtm=None) -> dict:
    """xyz (N,3); cls (N,) ASPRS codes (or zeros if absent)."""
    n = len(xyz)
    cls = np.asarray(cls)
    have_cls = np.isin(cls, [3, 4, 5, 6]).mean() > 0.02   # classified?
    ground = xyz[cls == 2] if (cls == 2).any() else xyz   # fallback: all
    slope_med, slope_rough = _slope_roughness(ground)
    area_px = pixel_size * pixel_size

    if have_cls:
        build_mask = (cls == 6)
        veg_mask = np.isin(cls, [3, 4, 5])
        build_frac = float(build_mask.mean())
        veg_frac = float(veg_mask.mean())
        ground_frac = float((cls == 2).mean())
        bxy = xyz[build_mask][:, :2]
    else:
        # nDSM fallback: reuse the caller's DTM if given, else triangulate
        if dtm is not None:
            dem = dtm
        else:
            from .gt_dtm import rasterize_ground
            dem, _ = rasterize_ground(ground, origin, pixel_size, H, W)
        r, c = _grid_index(xyz[:, :2], origin, pixel_size, H, W)
        ndsm = xyz[:, 2] - dem[r, c]
        tall = ndsm > ndsm_build_h
        veg_low = (ndsm > ndsm_veg_h) & (ndsm <= ndsm_build_h)
        # building vs veg among tall: planar (low local-z spread) -> building
        # approximate planarity by per-cell z std of tall points
        zr, zc = r[tall], c[tall]
        if tall.sum() > 0:
            key = zr * W + zc
            order = np.argsort(key)
            stds = _per_group_std(key[order], xyz[tall, 2][order])
            planar = stds < 0.5
            build_frac = float((tall.sum() * planar.mean()) / max(n, 1))
            veg_frac = float((veg_low.sum() + tall.sum() * (1 - planar.mean()))
                             / max(n, 1))
        else:
            build_frac, veg_frac = 0.0, float(veg_low.mean())
        ground_frac = float((ndsm.__abs__() < 0.3).mean())
        bxy = xyz[tall][:, :2]

    # largest connected building footprint (m^2) + component count
    build_max_area, n_components = 0.0, 0
    if len(bxy) > 0:
        grid = np.zeros((H, W), bool)
        r, c = _grid_index(bxy, origin, pixel_size, H, W)
        grid[r, c] = True
        lab, n_components = cc_label(grid)
        if n_components:
            sizes = np.bincount(lab.ravel())[1:]
            build_max_area = float(sizes.max() * area_px)

    return {"n_points": n, "slope_med_deg": _f(slope_med),
            "slope_rough_deg": _f(slope_rough), "build_frac": build_frac,
            "veg_frac": veg_frac, "ground_frac": ground_frac,
            "build_max_area_m2": build_max_area,
            "n_build_components": int(n_components),
            "classified": bool(have_cls)}


def _per_group_std(keys_sorted, vals_sorted):
    b = np.concatenate([[0], 1 + np.where(np.diff(keys_sorted))[0],
                        [keys_sorted.size]])
    out = []
    for i in range(len(b) - 1):
        seg = vals_sorted[b[i]:b[i + 1]]
        out.append(seg.std() if seg.size > 1 else 0.0)
    return np.asarray(out) if out else np.zeros(1)


def _f(x):
    return float(x) if (x is not None and np.isfinite(x)) else float("nan")
