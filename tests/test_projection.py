"""Projection correctness tests.

The original test used a near-symmetric plane (z = a*x + b*y), which a diagonal
TRANSPOSE passes silently -- that is exactly how the row/col swap went unnoticed.
These tests use an ASYMMETRIC scene and compare against the GT-DEM rasteriser,
so depth/GT misalignment (transpose) or non-square clipping fail loudly.
"""
import numpy as np
from e2e_dem_gf.model.projection import (depth_map_numpy, normalise,
                                         denormalise, ProjectionConfig)
from e2e_dem_gf.data.gt_dtm import rasterize_ground


def _corr(a, b):
    a = a.ravel(); b = b.ravel()
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def test_depth_aligns_with_gt_not_transpose():
    """Depth map and GT DEM must share the SAME (row=y, col=x) convention."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 50, 60000); y = rng.uniform(0, 50, 60000)
    z = 0.20 * x                                   # ramp purely in +x (asymmetric)
    cfg = ProjectionConfig(pixel_size=1.0, rho=3.0, trunc=3.0)
    d, ztop, org, zf = depth_map_numpy(np.c_[x, y, z], cfg); d = d + zf
    gt, _ = rasterize_ground(np.c_[x, y, z], np.array([0., 0.]),
                             cfg.pixel_size, d.shape[0], d.shape[1])
    assert _corr(d, gt) > 0.95, "depth not aligned with GT (orientation bug)"
    assert _corr(d, gt.T) < 0.5, "depth matches GT transpose (row/col swapped)"


def test_non_square_tile_not_clipped():
    """A wide (W>>H) tile must populate ~all columns, not just the first H."""
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 120, 40000); y = rng.uniform(0, 30, 40000); z = 0.05 * x
    d, ztop, org, zf = depth_map_numpy(np.c_[x, y, z],
                                       ProjectionConfig(1.0, 2.0, 2.0))
    filled = np.isfinite(d) & (d < ztop - 1e-6)
    assert filled.any(0).mean() > 0.9, "non-square tile is clipped"


def test_recovers_sloped_ground_roundtrip():
    rng = np.random.default_rng(0)
    n = 40000
    x = rng.uniform(0, 60, n); y = rng.uniform(0, 60, n)
    z = 10 + 0.05 * x + 0.03 * y + rng.normal(0, 0.03, n)
    d, ztop, org, _zf = depth_map_numpy(np.c_[x, y, z], ProjectionConfig(0.5, 6))
    assert np.isnan(d).sum() == 0
    nm = normalise(d, ztop)
    assert abs(denormalise(nm, ztop) - d).max() < 1e-4
