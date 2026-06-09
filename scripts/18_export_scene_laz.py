#!/usr/bin/env python3
"""Scene-level ground filtering with overlap blending (Xu et al. SS III-D).

Processes whole COASTAL SCENES (each parent COPC), not isolated tiles. The
scene is tiled into OVERLAPPING 128 m patches; the pillar generator + GF
classifier run per patch; the per-point ground PROBABILITY is blended
across overlaps with a LINEAR FEATHER (the paper averages overlapping
predictions -- the feather is the smooth-seam variant), then thresholded at
0.5 -> seam-free classification. Output: one georeferenced EPSG:27700 LAZ
per scene.

Per-patch inputs and the decision match training/validation exactly:
  - pillar pp = (out-grid xy, [z_n, intensity robust-z, returns]),
  - everything zfloor-shifted, ztop = post-shift range,
  - ground iff sigmoid(gf_logits(feat, xy, z-DEM, z_n, inten, nret)) > 0.5.
A 128 m tile at 0.5 m == the 256-px model grid, so no resize is needed and
the depth grid is built by max-binning exactly as 12_prep does.

Two deliberate scene-vs-tile differences (documented):
  - the temporal prior is OFF (extra=None) -- the prior is a per-tile cache
    product, not reconstructed from the raw COPC; per-tile parity export
    (prior included) is scripts/17_export_laz.py;
  - zfloor uses the depth grid's own minimum (the GT-min term is
    unavailable without a TIN), a sub-metre offset on z_n.

    python scripts/18_export_scene_laz.py \\
        --config configs/defra_eadtm.yaml \\
        --ckpt   /root/runs/e2e_dem_gf_eadtm/best.pt \\
        --sel    /root/uk_raw/steepcoast/selection.json \\
        --out-dir /root/steepcoast_scene_laz \\
        --tile-m 128 --overlap-m 32
"""
import argparse
import json
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                      "expandable_segments:True")

import numpy as np

PXL = 0.5
OUT = 256                       # 128 m / 0.5 m -- equals the model grid


def scene_tiles(x, y, tile_m, overlap_m, min_points):
    """Yield (mask, (x0,x1,y0,y1)) over an overlapping grid covering xy."""
    step = max(1.0, tile_m - overlap_m)
    xmin, ymin, xmax, ymax = x.min(), y.min(), x.max(), y.max()
    nx = max(1, int(np.ceil((xmax - xmin - tile_m) / step)) + 1)
    ny = max(1, int(np.ceil((ymax - ymin - tile_m) / step)) + 1)
    for iy in range(ny):
        y0 = ymin + iy * step
        y1 = y0 + tile_m
        for ix in range(nx):
            x0 = xmin + ix * step
            x1 = x0 + tile_m
            m = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
            if int(m.sum()) >= min_points:
                yield m, (x0, x1, y0, y1)


def edge_weight(px, py, bbox, ramp):
    """Linear feather: ~0 at the tile edge, 1 by `ramp` metres inside."""
    x0, x1, y0, y1 = bbox
    dx = np.minimum(px - x0, x1 - px)
    dy = np.minimum(py - y0, y1 - py)
    wx = np.clip(dx / max(ramp, 1e-6), 0.0, 1.0)
    wy = np.clip(dy / max(ramp, 1e-6), 0.0, 1.0)
    return wx * wy + 1e-3          # floor so interior-only points still count


def tile_depth(px, py, pz, x0, y0):
    """Max-z grid over the 256-px tile (12_prep binning) -> (depth, zfloor,
    ztop, gx, gy). NaN where no points."""
    gx = np.clip(((px - x0) / PXL).astype(int), 0, OUT - 1)
    gy = np.clip(((py - y0) / PXL).astype(int), 0, OUT - 1)
    d = np.full((OUT, OUT), np.nan, np.float32)
    order = np.argsort(pz)                 # largest last -> max per cell
    d[gy[order], gx[order]] = pz[order].astype(np.float32)
    fin = d[np.isfinite(d)]
    zfloor = float(fin.min()) if fin.size else 0.0
    ztop = float(max((fin.max() - zfloor) if fin.size else 0.0, 1e-3))
    return d, zfloor, ztop, gx, gy


def build_model(cfg, ckpt, dev):
    import torch
    from e2e_dem_gf.model.e2e_model import build_e2e_model
    model = build_e2e_model(cfg, dev)   # matches train.py (in_ch included)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    return model


def read_copc(path):
    import laspy
    las = laspy.read(path)
    x = np.asarray(las.x, np.float64)
    y = np.asarray(las.y, np.float64)
    z = np.asarray(las.z, np.float64)
    inten = (np.asarray(las.intensity) if hasattr(las, "intensity")
             else np.zeros(len(x)))
    nret = (np.asarray(las.number_of_returns)
            if hasattr(las, "number_of_returns") else np.ones(len(x)))
    return x, y, z, inten, nret


def write_laz(path, X, Y, Z, cls, inten, nret, epsg=27700):
    import laspy
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.offsets = [np.floor(X.min()), np.floor(Y.min()), np.floor(Z.min())]
    h.scales = [0.001, 0.001, 0.001]
    try:
        import pyproj
        h.add_crs(pyproj.CRS.from_epsg(epsg))
    except Exception:
        pass
    las = laspy.LasData(h)
    las.x = X
    las.y = Y
    las.z = Z
    las.classification = np.clip(cls, 0, 31).astype(np.uint8)
    las.intensity = np.clip(np.nan_to_num(inten), 0, 65535).astype(np.uint16)
    rn = np.clip(np.nan_to_num(nret, nan=1), 1, 15).astype(np.uint8)
    las.return_number = rn
    las.number_of_returns = rn
    las.write(path)


def filter_scene(model, x, y, z, inten, nret, cfg, dev, tile_m,
                 overlap_m, min_points, rule="classifier", theta=0.5,
                 point_chunk=4000):
    """Overlap-blended per-point ground probability over the whole scene.

    Each patch's generator input is built with the SAME helpers training used
    -- depth_map_torch (round-binned Gaussian splat) for the depth channel and
    surface_radiometry_rasters for the intensity + multi-return channels -- so
    the 3-channel raster matches the trained model (a 1-channel build silently
    dropped radiometry and mismatched the 3-ch stem). The per-point decision
    (classifier logits, or the residual rule) is computed per patch and the
    ground PROBABILITY is feathered across overlaps, then thresholded at 0.5.
    Temporal prior is OFF here (extra=None): the prev-epoch DTM is a per-tile
    cache product, not reconstructed from the raw COPC (see module docstring).
    """
    import torch
    import torch.nn.functional as F
    from e2e_dem_gf.model.projection import (ProjectionConfig,
                                             depth_map_torch, normalise)
    from e2e_dem_gf.model.threshold_head import sample_raster
    from e2e_dem_gf.data.radiometry import (intensity_stats,
                                            normalize_intensity,
                                            nreturns_features,
                                            surface_radiometry_rasters)
    proj = ProjectionConfig(
        pixel_size=float(cfg["projection"]["pixel_size"]),
        cell_reduce=True)   # 1 pt/pixel before the Gaussian splat:
                            # bounds memory, sub-cm vs exact (>0.9999)
    out_size = int(cfg["train"]["out_size"])
    in_ch = int(getattr(model, "in_ch", 1))
    use_radio = in_ch >= 3
    s_med = s_iqr = None
    if use_radio and inten is not None:
        s_med, s_iqr = intensity_stats(np.asarray(inten))
    prob = np.zeros(len(x), np.float64)
    wsum = np.zeros(len(x), np.float64)
    ramp = max(overlap_m, 1.0)
    for m, bbox in scene_tiles(x, y, tile_m, overlap_m, min_points):
        idx = np.where(m)[0]
        pts = np.stack([x[idx], y[idx], z[idx]], 1).astype(np.float64)
        depth_m, ztop, org, zfloor = depth_map_torch(
            pts, proj, device=dev, point_chunk=int(point_chunk))
        H, W = int(depth_m.shape[0]), int(depth_m.shape[1])
        org = np.asarray(org, np.float64)
        ztop = float(max(ztop, 1e-3))
        d = normalise(depth_m.detach().cpu().numpy(), ztop)
        pin = (normalize_intensity(np.asarray(inten[idx]), s_med, s_iqr)
               .astype(np.float32) if (use_radio and inten is not None)
               else np.zeros(len(idx), np.float32))
        pnr = (nreturns_features(np.asarray(nret[idx]))[0].astype(np.float32)
               if (use_radio and nret is not None)
               else np.zeros(len(idx), np.float32))
        chans = [torch.from_numpy(d).float()[None, None]]
        if use_radio:
            inten_r, rets_r = surface_radiometry_rasters(
                pts,
                (np.asarray(inten[idx]) if inten is not None
                 else np.zeros(len(idx))),
                (np.asarray(nret[idx]) if nret is not None
                 else np.ones(len(idx))),
                org, H, W, proj.pixel_size, median=s_med, iqr=s_iqr)
            chans.append(torch.from_numpy(inten_r).float()[None, None])
            chans.append(torch.from_numpy(rets_r).float()[None, None])
        xin = torch.cat(chans, 1).to(dev)
        if (H, W) != (out_size, out_size):
            xin = F.interpolate(xin, size=(out_size, out_size),
                                mode="bilinear", align_corners=False)
        # point grid coords in the OUT_SIZE model grid (org-relative, scaled
        # to absorb the patch-extent vs out_size resize)
        sx = out_size / max(W, 1)
        sy = out_size / max(H, 1)
        gx = np.clip((pts[:, 0] - org[0]) / proj.pixel_size * sx,
                     0, out_size - 1.001)
        gy = np.clip((pts[:, 1] - org[1]) / proj.pixel_size * sy,
                     0, out_size - 1.001)
        xy_o = torch.from_numpy(np.stack([gx, gy], 1)
                                .astype(np.float32))[None].to(dev)
        pz = (pts[:, 2] - zfloor).astype(np.float32)
        z_n = (2.0 * pz / ztop - 1.0).astype(np.float32)
        with torch.no_grad():
            o = model(xin)
            dem_t = (o["Y"].float() + 1.0) * ztop / 2.0      # (1,1,out,out) m
            dem_p = sample_raster(dem_t, xy_o)               # (1,n) zfloor-rel
            pz_t = torch.from_numpy(pz)[None].to(dev)
            if rule == "residual":
                p = (torch.abs(pz_t - dem_p)
                     < float(theta)).float()[0].cpu().numpy()
            else:
                lg = model.gf_logits(o["feat"].float(), xy_o, pz_t - dem_p,
                                     torch.from_numpy(z_n)[None].to(dev),
                                     torch.from_numpy(pin)[None].to(dev),
                                     torch.from_numpy(pnr)[None].to(dev),
                                     extra=None)
                p = torch.sigmoid(lg)[0].cpu().numpy()
        w = edge_weight(x[idx], y[idx], bbox, ramp)
        prob[idx] += np.asarray(p, np.float64) * w
        wsum[idx] += w
    seen = wsum > 0
    ground = np.zeros(len(x), bool)
    ground[seen] = (prob[seen] / wsum[seen]) > 0.5
    return ground, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out-dir", default="/root/steepcoast_scene_laz")
    ap.add_argument("--tile-m", type=float, default=128.0)
    ap.add_argument("--overlap-m", type=float, default=32.0)
    ap.add_argument("--min-points", type=int, default=500)
    ap.add_argument("--rule", choices=["classifier", "residual"],
                    default="classifier",
                    help="residual = paper hard rule |z-DEM|<theta")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--device", default=None,
                    help="cuda|cpu (default: cuda if available). Use "
                         "cpu to avoid competing with a training run.")
    ap.add_argument("--point-chunk", type=int, default=4000,
                    help="points per splat chunk; lower if CUDA OOM")
    a = ap.parse_args()
    import yaml
    import torch
    cfg = yaml.safe_load(open(a.config))
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    print(f"[18] device={dev}  point_chunk={a.point_chunk}")
    model = build_model(cfg, a.ckpt, dev)
    sel = json.load(open(a.sel))
    scenes = {}
    for s in sel:                          # one COPC per cell
        scenes[s["copc"]] = s["cell"]
    os.makedirs(a.out_dir, exist_ok=True)
    for copc, cell in scenes.items():
        if not os.path.exists(copc):
            print(f"[18] missing COPC {copc}; skip")
            continue
        x, y, z, inten, nret = read_copc(copc)
        print(f"[18] {cell}: {len(x)} pts; overlapping "
              f"{a.tile_m:.0f} m tiles, {a.overlap_m:.0f} m overlap")
        ground, seen = filter_scene(model, x, y, z, inten, nret, cfg, dev,
                                    a.tile_m, a.overlap_m, a.min_points,
                                    rule=a.rule, theta=a.theta,
                                    point_chunk=a.point_chunk)
        cls = np.where(ground, 2, 1).astype(np.uint8)
        outp = os.path.join(a.out_dir, f"{cell}_scene_gf.laz")
        write_laz(outp, x, y, z, cls, inten, nret)
        print(f"   ground={int(ground.sum())} ({100.0 * ground.mean():.1f}%)"
              f"  covered={100.0 * seen.mean():.1f}%  -> "
              f"{os.path.basename(outp)}")
        if dev == "cuda":
            torch.cuda.empty_cache()
    print(f"[18] wrote {len(scenes)} scene LAZ files to {a.out_dir}")


if __name__ == "__main__":
    main()
