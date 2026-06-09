"""Reference DEM rasterisation from ground points (TIN-style).

OpenGF built GT DEMs with ArcGIS 'LAS Dataset To Raster' (triangulation +
natural-neighbour) then filled boundary nulls. The free equivalent:
Delaunay-linear interpolation (scipy griddata 'linear') with nearest-
neighbour fill at the hull boundary."""
from __future__ import annotations
import numpy as np
from scipy.interpolate import griddata

_RIO_WARNED = False


def rasterio_available():
    """True iff rasterio (needed to sample external EA DTM GeoTIFFs) imports."""
    try:
        import rasterio  # noqa: F401
        from rasterio.merge import merge  # noqa: F401
        return True
    except Exception:
        return False


def _disk(r: int):
    r = int(max(1, r))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def coverage_from_pixels(col, row, H, W, dilate_px: int = 10):
    """Boolean (H,W): True where a pixel has point support. Builds occupancy from
    integer pixel coords (col=x, row=y; same row=y/col=x convention as the depth
    grid) and dilates by ``dilate_px`` so genuinely-sampled but sparse areas stay
    valid while large no-return voids stay False."""
    occ = np.zeros((H, W), bool)
    col = np.asarray(col); row = np.asarray(row)
    inb = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    occ[row[inb].astype(np.int64), col[inb].astype(np.int64)] = True
    if dilate_px and occ.any():
        from scipy.ndimage import binary_dilation
        occ = binary_dilation(occ, structure=_disk(dilate_px))
    return occ


def coverage_mask(xyz, origin, pixel_size, H, W, dilate_m: float = 5.0):
    """Boolean (H,W) point-support mask in METRES space. ``dilate_m`` is converted
    to pixels via ``pixel_size``. Pixels with no nearby return are False -- these
    are the no-data voids where the TIN GT is pure interpolation and must NOT be
    scored (RMSE) or trained against (reconstruction loss)."""
    col = np.floor((np.asarray(xyz[:, 0]) - origin[0]) / pixel_size).astype(np.int64)
    row = np.floor((np.asarray(xyz[:, 1]) - origin[1]) / pixel_size).astype(np.int64)
    return coverage_from_pixels(col, row, H, W, int(round(dilate_m / pixel_size)))


def rasterize_ground(ground_xyz: np.ndarray, origin, pixel_size, H, W,
                     decimate=False):
    """ground_xyz (M,3) class-2 points. Returns (dem HxW float32 metres,
    valid HxW bool). Pixel (r,c) centre = origin + ((c+.5),(r+.5))*px.

    NOTE on convention: row index r runs over Y (northing), col index c over
    X (easting) -- the SAME convention as ``model.projection.depth_map_numpy``.
    Keep the two in lock-step; a mismatch silently transposes depth vs GT.

    DEFAULT is the exact full-resolution TIN over every class-2 return, matching
    the paper (Sec. IV-B: the GT DEM is built by "TIN interpolation"). Passing
    ``decimate=True`` (preprocess: --decimate_gt) is a SPEED opt-in that first
    reduces the ground returns to one node per output pixel before triangulating,
    slashing the Delaunay cost. The node kept per cell is the one whose z is the
    per-cell MEDIAN -- robust and UNBIASED (unlike a per-cell minimum, which rides
    the bottom of the roughness/noise envelope and lets one spurious low return
    punch a divot). At a 0.5 m grid that reproduces the full TIN to ~cm, but it is
    an approximation, so it is off by default."""
    if ground_xyz.shape[0] < 3:
        return (np.full((H, W), np.nan, np.float32),
                np.zeros((H, W), bool))
    pts = ground_xyz[:, :2].astype(np.float64)
    val = ground_xyz[:, 2].astype(np.float64)
    if decimate and ground_xyz.shape[0] > 4:
        col = np.floor((pts[:, 0] - origin[0]) / pixel_size).astype(np.int64)
        row = np.floor((pts[:, 1] - origin[1]) / pixel_size).astype(np.int64)
        cid = row * (W + 2) + col
        order = np.lexsort((val, cid))           # by cell, then z ascending
        cs = cid[order]
        uniq, start, counts = np.unique(cs, return_index=True, return_counts=True)
        mid = order[start + counts // 2]         # the per-cell MEDIAN-z return
        pts, val = pts[mid], val[mid]            # real coords of that return
        if len(pts) < 3:
            pts = ground_xyz[:, :2].astype(np.float64)
            val = ground_xyz[:, 2].astype(np.float64)
    cx = origin[0] + (np.arange(W) + 0.5) * pixel_size
    cy = origin[1] + (np.arange(H) + 0.5) * pixel_size
    gx, gy = np.meshgrid(cx, cy)                       # (H,W)
    lin = griddata(pts, val, (gx, gy), method="linear")
    valid = np.isfinite(lin)
    if (~valid).any():                                 # fill hull exterior
        nn = griddata(pts, val, (gx, gy), method="nearest")
        lin = np.where(valid, lin, nn)
    return lin.astype(np.float32), valid


def sample_external_dtm(dtm_dir, world_origin, pixel_size, H, W,
                        nodata_tol=1e4):
    """Sample a directory of bare-earth DTM GeoTIFFs (e.g. the EA National
    LiDAR Programme / Composite DTM, EPSG:27700) onto this tile's grid.

    Returns an (H,W) float32 array in metres with the SAME (row=y, col=x)
    convention as ``rasterize_ground`` / ``depth_map_numpy``, or ``None`` if
    rasterio is unavailable or the tile is not covered (caller then falls back
    to the class-2 TIN). Pixel (r,c) centre = world_origin + ((c+.5),(r+.5))*px.

    Implementation: a windowed read via ``rasterio.merge.merge`` over only the
    GeoTIFFs whose bounds intersect the tile, sampled at pixel centres. Rows are
    flipped so that increasing r == increasing northing (north-up rasters store
    the first row at the TOP / max-y, opposite to our +y-with-row convention).
    """
    try:
        import glob, os
        import rasterio
        from rasterio.merge import merge as rio_merge
    except Exception:
        global _RIO_WARNED
        if not _RIO_WARNED:
            import sys
            print("[gt_dtm] WARNING: rasterio not importable -- external EA "
                  "DTM cannot be sampled; falling back to the class-2 TIN. "
                  "Install on this box:  pip install rasterio",
                  file=sys.stderr)
            _RIO_WARNED = True
        return None
    ox, oy = world_origin
    # tile bounds in world coords (note: our grid has +y increasing with row)
    minx, maxx = ox, ox + W * pixel_size
    miny, maxy = oy, oy + H * pixel_size
    files = []
    for pat in ("*.tif", "*.tiff", "*.TIF"):
        files += glob.glob(os.path.join(str(dtm_dir), "**", pat), recursive=True)
    srcs = []
    try:
        for fp in files:
            try:
                ds = rasterio.open(fp)
            except Exception:
                continue
            b = ds.bounds
            if b.right < minx or b.left > maxx or b.top < miny or b.bottom > maxy:
                ds.close(); continue            # no overlap
            srcs.append(ds)
        if not srcs:
            return None
        # Manual nodata-safe mosaic. rasterio.merge.merge initialises the output
        # to 0 and pastes nothing when the source nodata (-3.4e38) "cannot be
        # safely represented" (rasterio 1.5.x), yielding an all-zero surface that
        # silently corrupts the GT. Instead read each source's window, mask its
        # nodata to NaN explicitly, and nearest-sample onto our pixel centres via
        # the source's affine inverse (which maps world->pixel, handling the
        # north-up y-flip). First valid source wins per pixel.
        from rasterio.windows import from_bounds, Window
        cx = ox + (np.arange(W) + 0.5) * pixel_size          # (W,) easting
        cy = oy + (np.arange(H) + 0.5) * pixel_size          # (H,) northing
        gx, gy = np.meshgrid(cx, cy)                          # (H,W) world
        out = np.full((H, W), np.nan, np.float32)
        for ds in srcs:
            if not np.isnan(out).any():
                break
            try:
                win = from_bounds(minx, miny, maxx, maxy, ds.transform)
                win = win.round_offsets().round_lengths()
                win = win.intersection(Window(0, 0, ds.width, ds.height))
            except Exception:
                continue
            if win.width < 1 or win.height < 1:
                continue
            data = ds.read(1, window=win).astype(np.float32)  # (wh, ww)
            nod = ds.nodata
            if nod is not None:
                data[data == np.float32(nod)] = np.nan
            data[np.abs(data) > nodata_tol] = np.nan
            data[data < -9000.0] = np.nan                     # -9999 sentinel
            inv = ~ds.window_transform(win)                   # world -> win px
            fcol, frow = inv * (gx, gy)                        # (H,W) fractional
            ci = np.floor(np.asarray(fcol)).astype(np.int64)
            ri = np.floor(np.asarray(frow)).astype(np.int64)
            ok = ((ci >= 0) & (ci < data.shape[1])
                  & (ri >= 0) & (ri < data.shape[0]))
            samp = np.full((H, W), np.nan, np.float32)
            if ok.any():
                samp[ok] = data[ri[ok], ci[ok]]
            take = np.isnan(out) & ~np.isnan(samp)
            out[take] = samp[take]
        if np.isfinite(out).mean() < 0.05:                    # essentially empty
            return None
        return out
    finally:
        for ds in srcs:
            try: ds.close()
            except Exception: pass
