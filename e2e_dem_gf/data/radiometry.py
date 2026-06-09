"""Radiometry feature normalisation shared by preprocessing, the dataset, and
inference, so train and inference use IDENTICAL maths.

Why this matters
----------------
Raw ALS intensity is uncalibrated and SENSOR/FLIGHT specific: the same physical
surface returns different raw values across surveys because of gain, altitude,
and atmospheric differences (the EA additionally caps intensity to clip
outliers). If we fed raw intensity, a model trained on one survey's scale would
mis-read another's. The probe confirmed the useful signal is the *within-scene
contrast* between rock and vegetation, not the absolute value -- and that an
incidence/scan-angle "reflectivity" correction HURT on near-nadir ALS (it
divides by a noisy surface normal). So we normalise raw intensity, robustly and
per scene, and we do NOT calibrate to reflectivity.

Key property -- gain invariance
-------------------------------
We use a robust z-score: z = (I - median) / IQR, then clip to +/-clip and rescale
to [-1, 1]. If a survey applies a multiplicative gain g (I -> g*I), then
median -> g*median and IQR -> g*IQR, so z is UNCHANGED. Robust centring also
removes any additive offset. Hence the normalised intensity is invariant to the
per-survey gain/offset we cannot otherwise control, and -- because it adapts to
whatever scale/cap the data uses -- we do not need to know the EA cap value.

Number of returns needs no such treatment: it is an integer count, already
flight invariant. We expose (n-1)/(cap-1) in [0,1] and a multi-return flag.
"""
from __future__ import annotations
import numpy as np

INTENSITY_CLIP = 4.0          # robust z-scores beyond +/-clip are saturated
NRETURNS_CAP = 5              # number_of_returns is clamped to [1, cap] then scaled


def intensity_stats(intensity) -> tuple:
    """Robust per-tile centre/scale: (median, IQR). IQR is floored so a tile of
    near-uniform intensity does not blow up the z-score (degenerate denominator)."""
    I = np.asarray(intensity, np.float64)
    I = I[np.isfinite(I)]
    if I.size == 0:
        return 0.0, 1.0
    med = float(np.median(I))
    q1, q3 = np.percentile(I, [25.0, 75.0])
    iqr = float(q3 - q1)
    if iqr < 1e-6:                       # uniform tile -> fall back to a std-ish scale
        iqr = float(np.std(I)) or 1.0
    return med, iqr


def normalize_intensity(intensity, median, iqr, clip=INTENSITY_CLIP):
    """Robust z-score -> clip -> [-1, 1]. Gain/offset invariant (see module doc)."""
    I = np.asarray(intensity, np.float64)
    z = (I - median) / (iqr + 1e-6)
    z = np.clip(z, -clip, clip) / clip
    return z.astype(np.float32)


def nreturns_features(number_of_returns, cap=NRETURNS_CAP):
    """Return (n_norm in [0,1], is_multi in {0,1}) from number_of_returns.
    n_norm = (clamp(n,1,cap)-1)/(cap-1); is_multi = n>1 (penetrable surface)."""
    n = np.asarray(number_of_returns, np.float64)
    n_norm = (np.clip(n, 1, cap) - 1.0) / float(max(cap - 1, 1))
    is_multi = (n > 1).astype(np.float32)
    return n_norm.astype(np.float32), is_multi


def surface_radiometry_rasters(xyz, intensity, number_of_returns, origin,
                               H, W, pixel_size, median=None, iqr=None):
    """Rasterise per-point radiometry onto the SAME (row=y, col=x) grid as the
    depth projection, to feed the generator as extra input channels.

    Per pixel we take the SURFACE return -- the point with the lowest z in that
    pixel, i.e. the one the lower-envelope depth represents -- and store:
      * intensity channel: that surface point's intensity, robustly normalised
        (gain-invariant z-score, see normalize_intensity); and
      * returns channel: the fraction of the pixel's returns that are multi-
        return (number_of_returns > 1) -- high over penetrable vegetation, ~0
        over solid rock/ground. This is the cue that lets the generator tell a
        single-return rock (raise the DTM) from a multi-return bush (do not).
    Empty pixels are 0 in both channels. ``median``/``iqr`` let the caller pass
    scene-level intensity stats (inference); otherwise they are computed here
    (per-tile, preprocessing). Returns (intensity_HxW f32 in [-1,1],
    returns_HxW f32 in [0,1])."""
    x = np.asarray(xyz[:, 0], np.float64); y = np.asarray(xyz[:, 1], np.float64)
    z = np.asarray(xyz[:, 2], np.float64)
    I = np.asarray(intensity, np.float64)
    nr = np.asarray(number_of_returns, np.float64)
    # Assign points to pixels with the SAME rule the depth projection uses: the
    # splat in projection.depth_map_* centres each point at round(frac) and takes
    # the per-pixel max, so depth pixel (r,c) most represents the point whose
    # fractional coords round to (r,c). Binning radiometry by round() (not floor)
    # therefore picks, for pixel (r,c), the surface point that the depth channel
    # at (r,c) also represents -- so the stacked [depth, intensity, returns] input
    # channels register pixel-for-pixel. (floor() offset them by up to one pixel
    # in sparse cells, describing slightly different physical points.)
    col = np.round((x - origin[0]) / pixel_size).astype(np.int64)
    row = np.round((y - origin[1]) / pixel_size).astype(np.int64)
    inb = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    col, row, z, I, nr = col[inb], row[inb], z[inb], I[inb], nr[inb]
    inten = np.zeros((H, W), np.float32)
    rets = np.zeros((H, W), np.float32)
    if col.size == 0:
        return inten, rets
    if median is None or iqr is None:
        median, iqr = intensity_stats(I)
    I_norm = normalize_intensity(I, median, iqr)              # gain-invariant
    cid = row * W + col
    # surface point per pixel = min-z; lexsort by (cid, z) -> first per cid
    order = np.lexsort((z, cid))
    cs = cid[order]
    first = np.ones(len(cs), bool); first[1:] = cs[1:] != cs[:-1]
    pid = cs[first]                                          # occupied pixel ids
    surf_I = I_norm[order][first]                            # surface intensity
    inten.reshape(-1)[pid] = surf_I
    # multi-return fraction per pixel
    multi = (nr > 1).astype(np.float64)
    cnt = np.bincount(cid, minlength=H * W).astype(np.float64)
    msum = np.bincount(cid, weights=multi, minlength=H * W)
    frac = np.zeros(H * W, np.float64)
    nz = cnt > 0
    frac[nz] = msum[nz] / cnt[nz]
    rets = frac.reshape(H, W).astype(np.float32)
    return inten, rets
