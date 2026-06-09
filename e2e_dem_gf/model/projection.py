"""Upward-perspective Gaussian depth-map projection.

Faithful implementation of Section III-A / Eq. (1) of
Xu et al., "End-to-End High-Quality DEM Generation and Ground Filtering
From ALS Point Clouds", IEEE TGRS 2026.

The point cloud is viewed from below (upward perspective): elevation is
flipped so the per-pixel MAX of a Gaussian-weighted splat selects the
locally-lowest (ground-like) returns, giving a smooth, density-robust
lower-envelope surface that the generator turns into a DEM.

    I_{u,v} = z_top - max_{p in P} [ Psi(|| (u,v) - (px,py) ||_2) * p_z' ]
    p_z'    = z_top - p_z            (flip)
    Psi(r)  = exp( -r^2 / (2 rho^2) )

Distances are in PIXEL units; rho is the bandwidth in pixels (paper: 10).
The kernel is truncated at `trunc`*rho, where `trunc` is fixed so the dropped
weight is below float32 epsilon -> the splat equals the exact Eq.(1) max at
float32 precision (see TRUNC_F32_EXACT), not an approximation.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


# Kernel truncation radius, in units of rho. We drop a point's Gaussian
# contribution once its weight has decayed below float32 machine epsilon, i.e.
# once exp(-(trunc*rho)^2 / (2 rho^2)) = exp(-trunc^2 / 2) <= eps_f32. Past this
# radius the contribution is below one float32 ulp of the z_top-scaled result, so
# it cannot change the per-pixel MAX in Eq.(1): the truncated splat then equals
# the exact infinite-support projection at float32 precision. This replaces the
# previous hand-picked 3-sigma cutoff (corr~0.9999, not exact) with a cutoff
# derived purely from the arithmetic, so there is no arbitrary constant.
TRUNC_F32_EXACT: float = float(np.sqrt(-2.0 * np.log(np.finfo(np.float32).eps)))  # ~5.65


@dataclass
class ProjectionConfig:
    pixel_size: float = 0.5      # metres per pixel of the projection grid
    rho: float = 10.0            # Gaussian bandwidth, in PIXELS (paper: 10)
    trunc: float = TRUNC_F32_EXACT  # truncate kernel where the Gaussian weight
                                 # drops below float32 epsilon (exact Eq.1 max;
                                 # see TRUNC_F32_EXACT above). ~5.65*rho.
    pad: int = 0                 # extra border pixels around the extent
    cell_reduce: bool = False    # DEFAULT: exact per-point Gaussian splat of Eq.(1).
                                 # Set True (preprocess: --fast_projection) for the
                                 # SPEED approximation that pre-reduces points to one
                                 # (max-zf) point per pixel before splatting. Near-
                                 # exact for a lower-envelope max (corr>0.9999, sub-cm
                                 # MAE) but it is an approximation, so it is opt-in.


def _cell_reduce(fcol, frow, zf, H, W):
    """Keep, per integer pixel, the single point with the largest flipped
    elevation zf (its exact fractional coords). Numpy version."""
    cid = np.round(frow).astype(np.int64) * W + np.round(fcol).astype(np.int64)
    order = np.lexsort((zf, cid))            # sort by cell, then zf ascending
    cs = cid[order]
    keep = np.ones(len(cs), bool)
    keep[:-1] = cs[1:] != cs[:-1]            # last (max-zf) per cell
    sel = order[keep]
    return fcol[sel], frow[sel], zf[sel]


def _grid_shape(xy: np.ndarray, pixel_size: float, pad: int):
    xmin, ymin = xy.min(0)
    xmax, ymax = xy.max(0)
    W = int(np.ceil((xmax - xmin) / pixel_size)) + 1 + 2 * pad
    H = int(np.ceil((ymax - ymin) / pixel_size)) + 1 + 2 * pad
    origin = np.array([xmin, ymin]) - pad * pixel_size
    return H, W, origin


def depth_map_numpy(xyz: np.ndarray, cfg: ProjectionConfig):
    """Reference projection. Returns (depth_HxW_metres, ztop, origin_xy, zfloor).
    depth is in METRES (not yet normalised). Empty pixels == z_top.

    Raster convention (IMPORTANT): axis 0 = ROWS = y (northing), axis 1 =
    COLS = x (easting), pixel (r,c) centre at origin + ((c+.5),(r+.5))*px.
    This is the SAME convention as ``data.gt_dtm.rasterize_ground`` and the
    dataset's point->pixel mapping, so depth maps and GT DEMs are spatially
    aligned. (A previous version indexed acc[x, y], which silently produced a
    depth map TRANSPOSED relative to its GT DEM and clipped non-square tiles.)
    """
    xy = xyz[:, :2].astype(np.float64)
    z = xyz[:, 2].astype(np.float64)
    H, W, origin = _grid_shape(xy, cfg.pixel_size, cfg.pad)
    zfloor = float(z.min())                         # translate to min-0 (paper)
    z = z - zfloor
    ztop = float(z.max())
    zf = ztop - z                                   # flip (>= 0)
    fcol = (xy[:, 0] - origin[0]) / cfg.pixel_size  # x -> fractional COLUMN, [0,W)
    frow = (xy[:, 1] - origin[1]) / cfg.pixel_size  # y -> fractional ROW,    [0,H)
    if getattr(cfg, "cell_reduce", False):
        fcol, frow, zf = _cell_reduce(fcol, frow, zf, H, W)
    acc = np.zeros((H, W), np.float64)              # holds max(Psi * zf), [row,col]
    R = int(np.ceil(cfg.trunc * cfg.rho))
    inv2s2 = 1.0 / (2.0 * cfg.rho * cfg.rho)
    off = np.arange(-R, R + 1)
    DC, DR = np.meshgrid(off, off, indexing="ij")   # column/row offsets in the patch
    for i in range(fcol.shape[0]):
        cc, cr = int(round(fcol[i])), int(round(frow[i]))
        cols = cc + DC; rows = cr + DR
        d2 = (cols - fcol[i]) ** 2 + (rows - frow[i]) ** 2
        w = np.exp(-d2 * inv2s2) * zf[i]
        m = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        np.maximum.at(acc, (rows[m], cols[m]), w[m])
    depth = ztop - acc
    return depth.astype(np.float32), ztop, origin, zfloor


def normalise(depth_m: np.ndarray, ztop: float) -> np.ndarray:
    if ztop <= 0:
        return np.zeros_like(depth_m)
    return (2.0 * depth_m / ztop - 1.0).astype(np.float32)


def denormalise(norm: np.ndarray, ztop: float) -> np.ndarray:
    return ((norm + 1.0) * ztop / 2.0).astype(np.float32)


def depth_map_torch(xyz, cfg: ProjectionConfig, device="cuda",
                    point_chunk: int = 200_000):
    """Vectorised, chunked GPU splat. Returns (depth HxW tensor [m], ztop,
    origin). Identical to depth_map_numpy up to float precision.
    NOTE: requires torch; not exercised in CPU unit tests."""
    import torch
    if not torch.is_tensor(xyz):
        xyz = torch.as_tensor(np.asarray(xyz))
    xyz = xyz.to(device=device, dtype=torch.float32)
    xy, z = xyz[:, :2], xyz[:, 2]
    H, W, origin = _grid_shape(xy.detach().cpu().numpy(), cfg.pixel_size, cfg.pad)
    zfloor = float(z.min().item())                  # translate to min-0 (paper)
    z = z - zfloor
    ztop = float(z.max().item())
    zf = ztop - z
    org = torch.tensor(origin, device=device, dtype=torch.float32)
    fcol = (xy[:, 0] - org[0]) / cfg.pixel_size      # x -> COLUMN coord, [0,W)
    frow = (xy[:, 1] - org[1]) / cfg.pixel_size      # y -> ROW coord,    [0,H)
    if getattr(cfg, "cell_reduce", False):
        # keep one (max-zf) point per pixel -> far fewer points to splat
        cid = (torch.round(frow).long() * W + torch.round(fcol).long())
        key = cid.double() * (float(zf.max().item()) + 1.0) + zf.double()
        order = torch.argsort(key)
        cs = cid[order]
        keep = torch.ones_like(cs, dtype=torch.bool)
        keep[:-1] = cs[1:] != cs[:-1]
        sel = order[keep]
        fcol, frow, zf = fcol[sel], frow[sel], zf[sel]
    R = int(np.ceil(cfg.trunc * cfg.rho))
    inv2s2 = 1.0 / (2.0 * cfg.rho * cfg.rho)
    off = torch.arange(-R, R + 1, device=device)
    DC, DR = torch.meshgrid(off, off, indexing="ij")  # column/row offsets
    DC, DR = DC.reshape(-1), DR.reshape(-1)
    acc = torch.zeros(H * W, device=device, dtype=torch.float32)
    for s in range(0, fcol.shape[0], point_chunk):
        e = min(s + point_chunk, fcol.shape[0])
        cc = torch.round(fcol[s:e]).long().unsqueeze(1)
        cr = torch.round(frow[s:e]).long().unsqueeze(1)
        cols = cc + DC.unsqueeze(0); rows = cr + DR.unsqueeze(0)
        d2 = (cols - fcol[s:e, None]) ** 2 + (rows - frow[s:e, None]) ** 2
        w = torch.exp(-d2 * inv2s2) * zf[s:e, None]
        valid = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        flat = (rows * W + cols).clamp_(0, H * W - 1)  # row-major: row*W + col
        acc.scatter_reduce_(0, flat[valid], w[valid],
                            reduce="amax", include_self=True)
    return (ztop - acc).reshape(H, W), ztop, origin, zfloor
