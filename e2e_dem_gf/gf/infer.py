"""Tiled inference + seam-free merge + ground filtering.

For a large scene we tile into OVERLAPPING patches, build each patch's generator
input (depth projection, plus -- when the generator was trained with radiometry
-- the intensity and multi-return-fraction rasters), run the generator to get a
DEM and the learnable threshold field theta, resize each back to metres, and
accumulate BOTH rasters into scene buffers. Overlapping tiles are combined by
PLAIN AVERAGING (Xu et al. §III-D: overlapping predictions are "averaged"), the
default. A cosine feather over the overlap is available (feather=True) as an
optional engineering smoothing of the tile seam; it is NOT what the paper does.
Because the merged DEM *and* theta are continuous, classifying once on the merged
grid removes seams (and theta, being a dense field, also varies WITHIN a tile).

Ground filtering is the paper's hard rule: ground iff |z - DEM| < theta (a dense
per-pixel theta from the head, or a scalar fallback). Radiometry influences the
result ONLY through the DEM the generator produced from it -- there is no
per-point radiometry classifier and no temperature.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from ..model.projection import depth_map_torch, normalise, denormalise, ProjectionConfig
from ..data.tiling import tile_indices
from ..data.radiometry import intensity_stats, surface_radiometry_rasters, normalize_intensity, nreturns_features


def _feather(h, w, edge):
    """Cosine taper -> ~0 at borders, 1 in the centre (smooth blend)."""
    wy = np.ones(h); wx = np.ones(w)
    e = max(1, int(edge))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, e))
    wy[:e] = ramp; wy[-e:] = ramp[::-1]
    wx[:e] = ramp; wx[-e:] = ramp[::-1]
    return np.outer(wy, wx).astype(np.float32)


@torch.no_grad()
def merge_tiles(model, xyz, proj: ProjectionConfig, device="cuda",
                intensity=None, n_returns=None,
                tile_m=256.0, overlap_m=30.0, out_size=256, amp=True,
                feather=False):
    """Returns (dem_HxW [m], theta_HxW [m] or None, origin, px) on the scene grid.

    If the generator expects radiometry channels (model.in_ch == 3), each tile's
    intensity + multi-return-fraction rasters are built (gain-invariantly, using
    scene-level intensity stats) and stacked with the depth channel. ``intensity``
    /``n_returns`` are per-point arrays over the whole scene (zeros used if absent)."""
    in_ch = int(getattr(model, "in_ch", 1))
    use_radio = in_ch >= 3
    xy = xyz[:, :2]
    xmin, ymin = xy.min(0)
    px = proj.pixel_size
    Hs = int(np.ceil((xy[:, 1].max() - ymin) / px)) + 1
    Ws = int(np.ceil((xy[:, 0].max() - xmin) / px)) + 1
    dem_acc = np.zeros((Hs, Ws), np.float64); w_acc = np.zeros((Hs, Ws), np.float64)
    th_acc = np.zeros((Hs, Ws), np.float64)
    # scene-level INPUT rasters, accumulated exactly like the DEM, so the
    # per-point head sees the same features at eval as in training
    # (seam-free; per-tile depth normalisation blends mildly at overlaps).
    want_inp = bool(getattr(model, "point_theta", False))
    inp_acc = (np.zeros((3, Hs, Ws), np.float32) if want_inp else None)
    has_theta = getattr(model, "learn_threshold", False)
    # scene-level intensity stats (gain-invariant; matches per-tile preprocessing)
    s_med = s_iqr = None
    if use_radio and intensity is not None:
        s_med, s_iqr = intensity_stats(np.asarray(intensity))
    model.eval()
    edge_px = int(overlap_m / px)
    for t in tile_indices(xy, tile_size=tile_m, overlap=overlap_m, min_points=500):
        m = t["mask"]; pts = xyz[m]
        depth_m, ztop, org, zfloor = depth_map_torch(pts, proj, device=device)
        H, W = depth_m.shape
        d = normalise(depth_m.cpu().numpy(), ztop)
        chans = [torch.from_numpy(d).float()[None, None]]
        if use_radio:
            if intensity is not None:
                inten_r, rets_r = surface_radiometry_rasters(
                    pts, intensity[m],
                    (n_returns[m] if n_returns is not None else np.ones(int(m.sum()))),
                    org, H, W, px, median=s_med, iqr=s_iqr)
            else:                                   # generator wants 3ch, none given
                inten_r = np.zeros((H, W), np.float32); rets_r = np.zeros((H, W), np.float32)
            chans.append(torch.from_numpy(inten_r).float()[None, None])
            chans.append(torch.from_numpy(rets_r).float()[None, None])
        xin = torch.cat(chans, 1).to(device)        # (1,C,H,W)
        xin = F.interpolate(xin, size=(out_size, out_size), mode="bilinear",
                            align_corners=False)
        with torch.autocast(device_type=device.split(":")[0],
                            dtype=torch.bfloat16, enabled=amp):
            out = model(xin)
        dem = F.interpolate(out["Y"], size=(H, W), mode="bilinear",
                            align_corners=False)[0, 0].float().cpu().numpy()
        dem = denormalise(dem, ztop) + zfloor          # -> absolute metres
        r0 = int(round((org[1] - ymin) / px)); c0 = int(round((org[0] - xmin) / px))
        # Paper merges overlapping tiles by plain averaging (uniform weights ->
        # arithmetic mean where tiles overlap). The cosine feather is an optional
        # seam smoother, not the paper's rule, so it is opt-in.
        fw = _feather(H, W, edge_px) if feather else np.ones((H, W), np.float32)
        rs, re_ = max(0, r0), min(Hs, r0 + H)
        cs, ce = max(0, c0), min(Ws, c0 + W)
        lr, lc = rs - r0, cs - c0
        sub = (slice(lr, lr + (re_ - rs)), slice(lc, lc + (ce - cs)))
        dem_acc[rs:re_, cs:ce] += dem[sub] * fw[sub]
        w_acc[rs:re_, cs:ce] += fw[sub]
        if want_inp:
            xb = F.interpolate(xin.float(), size=(H, W), mode="bilinear",
                               align_corners=False)[0].cpu().numpy()
            inp_acc[:, rs:re_, cs:ce] += xb[:, sub[0], sub[1]] * fw[sub]
        if has_theta:
            th = F.interpolate(out["theta"], size=(H, W), mode="bilinear",
                               align_corners=False)[0, 0].float().cpu().numpy()
            th_acc[rs:re_, cs:ce] += th[sub] * fw[sub]
    w_acc[w_acc == 0] = 1.0
    dem = (dem_acc / w_acc).astype(np.float32)
    theta = (th_acc / w_acc).astype(np.float32) if has_theta else None
    inp = ((inp_acc / w_acc).astype(np.float32) if want_inp else None)
    return dem, theta, inp, np.array([xmin, ymin]), px


def infer_scene(model, xyz, proj: ProjectionConfig, device="cuda",
                theta_scalar=0.5, intensity=None, n_returns=None, **kw):
    """Full GF on a scene -> dict(pred_ng (N,) bool, dem, theta, origin, px).

    Classification is the paper's hard rule |z - DEM| < theta. theta is,
    in order of capability: the per-POINT head (field + input rasters +
    signed residual + the point's own intensity/returns), else the
    per-pixel learned field, else the scalar."""
    if getattr(model, "pillar", None) is not None:
        raise RuntimeError(
            "encoder=pillar: scene-merged evaluation (07) ships "
            "in v1.1; use validation metrics and "
            "scripts/render_tile.py meanwhile")
    dem, theta, inp, origin, px = merge_tiles(model, xyz, proj,
                                              device=device,
                                              intensity=intensity,
                                              n_returns=n_returns, **kw)
    gx = np.clip(((xyz[:, 0] - origin[0]) / px).astype(int), 0, dem.shape[1] - 1)
    gy = np.clip(((xyz[:, 1] - origin[1]) / px).astype(int), 0, dem.shape[0] - 1)
    dem_pp = dem[gy, gx]
    resid = np.abs(xyz[:, 2] - dem_pp)
    th_pp = (theta[gy, gx] if theta is not None else None)
    th_pt = None
    if (getattr(model, "point_theta", False) and inp is not None
            and th_pp is not None):
        if intensity is not None:
            _im, _iq = intensity_stats(np.asarray(intensity))
            pin = normalize_intensity(np.asarray(intensity), _im, _iq)
        else:
            pin = np.zeros(len(xyz), np.float32)
        if n_returns is not None:
            pnr = nreturns_features(np.asarray(n_returns))[0]
            pnr = pnr.astype(np.float32)
        else:
            pnr = np.zeros(len(xyz), np.float32)
        v = np.stack([th_pp.astype(np.float32),
                      inp[0, gy, gx], inp[1, gy, gx], inp[2, gy, gx],
                      pin.astype(np.float32), pnr], 1)
        use_ctx = bool(getattr(model, "point_context", False))
        if use_ctx:
            # scene-level cylinder neighbours: identical token recipe to
            # training (rotation-invariant, scene robust-z intensity).
            from scipy.spatial import cKDTree
            _r = float(getattr(model, "point_context_radius_m", 10.0))
            _k = max(int(getattr(model, "point_context_k", 32)), 2)
            _t = cKDTree(xyz[:, :2], balanced_tree=False,
                         compact_nodes=False)
            _iN = pin.astype(np.float32)
            _nN = pnr.astype(np.float32)
        dvc = next(model.point_head.parameters()).device
        outs = []
        with torch.no_grad():
            for i0 in range(0, len(v), 250_000):
                i1 = min(i0 + 250_000, len(v))
                vb = torch.from_numpy(v[i0:i1]).to(dvc)[None]
                nb = mk = None
                if use_ctx:
                    qd, qi = _t.query(xyz[i0:i1, :2], k=_k,
                                      distance_upper_bound=_r, workers=-1)
                    okq = np.isfinite(qd)
                    qi2 = np.where(okq, qi, 0)
                    dz = ((xyz[qi2, 2] - xyz[i0:i1, 2][:, None])
                          .astype(np.float32) / _r)
                    dl = (np.where(okq, qd, 0.0) / _r).astype(np.float32)
                    nf = np.stack([dl, dz * okq, _iN[qi2] * okq,
                                   _nN[qi2] * okq], -1).astype(np.float32)
                    nb = torch.from_numpy(nf).to(dvc)[None]
                    mk = torch.from_numpy(okq.astype(np.float32)).to(dvc)[None]
                outs.append(model.point_head(vb, nbr=nb, nbr_mask=mk)[0]
                            .float().cpu().numpy())
        th_pt = (np.concatenate(outs) if outs
                 else np.zeros(0, np.float32))
        ground = resid < th_pt
    else:
        th = th_pp if th_pp is not None else float(theta_scalar)
        ground = resid < th
    return {"pred_ng": ~ground, "resid": resid, "theta_pp": th_pp,
            "theta_pt": th_pt,
            "dem": dem, "theta": theta, "origin": origin, "px": px}
