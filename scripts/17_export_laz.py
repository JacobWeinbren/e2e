#!/usr/bin/env python3
"""Ground-filter steep-coastal tiles with best.pt and write georeferenced,
classified LAZ -- one per tile (CHANGES #60).

The per-point ground decision is IDENTICAL to validation:
    ground iff sigmoid(model.gf_logits(feat, xy, z-DEM, z_n, intensity,
              n_returns, temporal_extra)) > 0.5
Every point in the tile's pts.npz is classified (not just the training
subsample). World coordinates are recovered from the parent COPC's true
point-minimum -- the same origin 12_prep used (x0 = floor(xmin/128)*128,
tx0 = x0 + c*128) -- so output is EPSG:27700.

    python scripts/17_export_laz.py --config configs/defra_eadtm.yaml \\
        --ckpt /root/runs/e2e_dem_gf_eadtm/best.pt \\
        --sel  /root/uk_raw/steepcoast/selection.json \\
        --out-dir /root/steepcoast_laz
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

STEP_M = 128.0          # tile pitch in 12_prep (TPX*PS = 256*0.5)


def parse_rc(tile_id):
    m = re.search(r"_r(\d+)c(\d+)$", tile_id)
    if not m:
        raise ValueError(f"cannot parse r/c from {tile_id}")
    return int(m.group(1)), int(m.group(2))


def tile_origin(copc_xmin, copc_ymin, r, c, step=STEP_M):
    """World origin of tile (r,c), reproducing 12_prep's flooring."""
    x0 = np.floor(copc_xmin / step) * step
    y0 = np.floor(copc_ymin / step) * step
    return x0 + c * step, y0 + r * step


def copc_mins(path):
    import laspy
    with laspy.open(path) as f:
        mn = f.header.mins
    return float(mn[0]), float(mn[1])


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
    if inten is not None:
        las.intensity = np.clip(np.nan_to_num(inten), 0,
                                65535).astype(np.uint16)
    if nret is not None:
        rn = np.clip(np.nan_to_num(nret, nan=1), 1, 15).astype(np.uint8)
        las.return_number = rn
        las.number_of_returns = rn
    las.write(path)


def build_model(cfg, ckpt, dev):
    import torch
    from e2e_dem_gf.model.e2e_model import build_e2e_model
    model = build_e2e_model(cfg, dev)   # matches train.py (in_ch included)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out-dir", default="/root/steepcoast_laz")
    ap.add_argument("--rule", choices=["classifier", "residual"],
                    default="classifier",
                    help="residual = paper hard rule |z-DEM|<theta"
                         " on the predicted DEM (no classifier bias)")
    ap.add_argument("--theta", type=float, default=0.5)
    a = ap.parse_args()
    import yaml
    import torch
    from torch.utils.data import DataLoader
    from e2e_dem_gf.data.dataset import DEMTileDataset, pp_collate
    from e2e_dem_gf.model.threshold_head import sample_raster
    from e2e_dem_gf.data.radiometry import (intensity_stats,
                                            normalize_intensity,
                                            nreturns_features)
    cfg = yaml.safe_load(open(a.config))
    P, tr = cfg["paths"], cfg["train"]
    sel = json.load(open(a.sel))
    tids = [s["tile_id"] for s in sel]
    copc = {s["tile_id"]: s["copc"] for s in sel}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, a.ckpt, dev)
    px = float(cfg["projection"]["pixel_size"])
    _plc = (cfg["model"].get("encoder", "projection") == "pillar")
    ds = DEMTileDataset(P["prep_root"], tids, pixel_size=px,
                        out_size=tr["out_size"], n_points=tr["n_points"],
                        augment=False, emit_pillars=_plc,
                        emit_p2p=cfg["model"].get("p2p_meanflow", False))
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=pp_collate)
    os.makedirs(a.out_dir, exist_ok=True)
    gf_temporal = bool(cfg["model"].get("gf_temporal", False))

    def _pp(batch):
        if "pp_xy" not in batch:
            return None
        return (batch["pp_xy"].to(dev).float(),
                batch["pp_attr"].to(dev).float(),
                batch["pp_bidx"].to(dev))

    for batch in dl:
        tid = batch["tile_id"]
        tid = tid[0] if isinstance(tid, (list, tuple)) else tid
        x = batch["input"].to(dev)
        ztop = batch["ztop"].to(dev).float()
        zfloor = float(batch["zfloor"][0])
        with torch.no_grad():
            out = model(x, pp=_pp(batch))
        feat = out["feat"].float()
        dem_m = (out["Y"].float() + 1.0) * ztop.view(-1, 1, 1, 1) / 2.0
        z = np.load(Path(P["prep_root"]) / tid / "pts.npz")
        xyz = z["xyz"].astype(np.float64)
        inten = z["intensity"] if "intensity" in z.files else None
        nret = (z["number_of_returns"] if "number_of_returns" in z.files
                else None)
        N = len(xyz)
        gx = np.clip(xyz[:, 0] / px, 0, dem_m.shape[-1] - 1.001)
        gy = np.clip(xyz[:, 1] / px, 0, dem_m.shape[-2] - 1.001)
        xy = torch.from_numpy(np.stack([gx, gy], 1)
                              .astype(np.float32))[None].to(dev)
        pz = torch.from_numpy((xyz[:, 2] - zfloor)
                              .astype(np.float32))[None].to(dev)
        dem_p = sample_raster(dem_m, xy)                # (1,N)
        z_n = 2.0 * pz / ztop[:, None].clamp(min=1e-3) - 1.0
        pin = (normalize_intensity(inten, *intensity_stats(inten))
               .astype(np.float32) if inten is not None
               else np.zeros(N, np.float32))
        pnr = (nreturns_features(nret)[0].astype(np.float32)
               if nret is not None else np.zeros(N, np.float32))
        pin_t = torch.from_numpy(pin)[None].to(dev)
        pnr_t = torch.from_numpy(pnr)[None].to(dev)
        extra = None
        prevp = Path(P["prep_root"]) / tid / "prev_dtm_full.npy"
        if gf_temporal and prevp.exists():
            prev = np.load(prevp)
            gyi = np.clip(np.round(gy).astype(int), 0, prev.shape[0] - 1)
            gxi = np.clip(np.round(gx).astype(int), 0, prev.shape[1] - 1)
            pvd = (prev[gyi, gxi] - zfloor).astype(np.float32)
            pvo = np.isfinite(pvd).astype(np.float32)
            pvd = np.nan_to_num(pvd, nan=0.0)
            pvd_t = torch.from_numpy(pvd)[None].to(dev)
            pvo_t = torch.from_numpy(pvo)[None].to(dev)
            extra = torch.stack([(pz - pvd_t) * pvo_t / 10.0,
                                 (pvd_t - dem_p) * pvo_t / 10.0, pvo_t], -1)
        with torch.no_grad():
            if a.rule == "residual":
                ground = (torch.abs(pz - dem_p)
                          < a.theta)[0].cpu().numpy()
            else:
                lg = model.gf_logits(feat, xy, pz - dem_p, z_n, pin_t, pnr_t,
                                     extra=extra)
                ground = (torch.sigmoid(lg) > 0.5)[0].cpu().numpy()
        cls = np.where(ground, 2, 1).astype(np.uint8)   # ASPRS 2 = ground
        r, c = parse_rc(tid)
        cpath = copc.get(tid)
        if cpath and os.path.exists(cpath):
            xmin, ymin = copc_mins(cpath)
            tx0, ty0 = tile_origin(xmin, ymin, r, c)
            frame = "EPSG:27700"
        else:
            tx0, ty0 = 0.0, 0.0
            frame = "tile-local (COPC missing)"
        X = xyz[:, 0] + tx0
        Y = xyz[:, 1] + ty0
        Z = xyz[:, 2]
        outp = os.path.join(a.out_dir, f"{tid}_gf.laz")
        write_laz(outp, X, Y, Z, cls, inten, nret)
        print(f"  {tid}: {N} pts  ground={int(ground.sum())} "
              f"({100.0 * ground.mean():.1f}%)  {frame}  -> "
              f"{os.path.basename(outp)}")
    print(f"[17] wrote {len(sel)} LAZ files to {a.out_dir}")


if __name__ == "__main__":
    main()
