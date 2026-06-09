"""
Per-scene terrain steepness — used to pick a representative validation
set spanning the difficulty spectrum (the Multi-KPConv paper's key
observation is that ground-extraction quality is dominated by terrain
complexity, and "complex terrain" mostly means steep terrain).

Definition: bin ground points into N×N horizontal cells of `cell_size`
metres; in each cell with ≥6 ground points, fit a least-squares plane
z = ax + by + c and compute the slope angle

    theta = atan2( sqrt(a^2 + b^2), 1 )   (radians)

The scene-level steepness is the MEDIAN cell slope (in degrees), which
is robust to outlier cells (cliffs, single trees mis-classified as
ground, etc.). Returns a single float in [0°, 90°].

A flat fen: ~ 0.1°.  Rolling downs: 2-5°.  Lake District fells: 15°+.
Multi-KPConv paper's gully terrain: ~ 30-40°.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def compute_scene_steepness(
    xyz: np.ndarray,
    labels: np.ndarray,
    cell_size: float = 10.0,
    min_points_per_cell: int = 6,
    ground_label: int = 1,
) -> Tuple[float, dict]:
    """Compute scene-level median slope from ground points only.

    Args:
        xyz:         [N, 3] float (scene-local coords; we use bin-of-xy).
        labels:      [N] int — 0 non-ground, 1 ground.
        cell_size:   bin size, metres (10 m is enough to suppress single-
                     point noise without averaging away real slope).
        min_points_per_cell: skip cells below this count.

    Returns:
        steepness_deg:  median cell slope, degrees (single float)
        info:           dict with diagnostic per-quantile values
    """
    g = xyz[labels == ground_label]
    if g.shape[0] < min_points_per_cell * 4:
        # Too few ground points for the metric to be meaningful — could
        # be a coastal/water tile that EA never ground-classified, or
        # a totally-canopy scene. Signal "unusable" with NaN; the val
        # selector (select_val_scenes.py) drops these from the val set.
        # Earlier code returned 0.0 here which conflated "genuinely flat"
        # with "no ground labels" — a flatness of 0.0° then matched
        # against scenes that should have been rejected.
        return float("nan"), {
            "n_cells": 0, "n_ground_pts": int(g.shape[0]),
            "rejected": "too_few_ground_points",
        }

    # Bin by (gx, gy) integer indices.
    xy = g[:, :2]
    z = g[:, 2]
    bmin = xy.min(axis=0)
    idx = np.floor((xy - bmin) / float(cell_size)).astype(np.int64)
    # Combine to a single hash for grouping.
    nx = int(idx[:, 0].max()) + 1
    ny = int(idx[:, 1].max()) + 1
    if nx <= 0 or ny <= 0:
        return float("nan"), {
            "n_cells": 0, "n_ground_pts": int(g.shape[0]),
            "rejected": "degenerate_grid",
        }
    h = idx[:, 0] * ny + idx[:, 1]
    order = np.argsort(h, kind="stable")
    h_sorted = h[order]
    # Find run boundaries.
    boundaries = np.concatenate([[0],
                                  1 + np.where(np.diff(h_sorted))[0],
                                  [h_sorted.size]])
    slopes_deg = []
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        if (e - s) < min_points_per_cell:
            continue
        sel = order[s:e]
        x_c = xy[sel, 0]
        y_c = xy[sel, 1]
        z_c = z[sel]
        # Least-squares plane z ~ a x + b y + c.
        A = np.stack([x_c, y_c, np.ones_like(x_c)], axis=1).astype(np.float64)
        try:
            sol, *_ = np.linalg.lstsq(A, z_c.astype(np.float64), rcond=None)
        except np.linalg.LinAlgError:
            continue
        a, b, _ = sol
        theta = np.degrees(np.arctan2(np.sqrt(a * a + b * b), 1.0))
        slopes_deg.append(float(theta))

    if not slopes_deg:
        return float("nan"), {
            "n_cells": 0, "n_ground_pts": int(g.shape[0]),
            "rejected": "no_fittable_cells",
        }

    sl = np.asarray(slopes_deg)
    info = {
        "n_cells": int(sl.size),
        "n_ground_pts": int(g.shape[0]),
        "p25": float(np.percentile(sl, 25)),
        "p50": float(np.percentile(sl, 50)),
        "p75": float(np.percentile(sl, 75)),
        "p95": float(np.percentile(sl, 95)),
        "max": float(sl.max()),
    }
    return float(np.median(sl)), info
