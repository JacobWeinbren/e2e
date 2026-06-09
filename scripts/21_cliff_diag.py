#!/usr/bin/env python3
"""Cliff diagnostic (CHANGES #63): run best.pt on CLEAN CACHE cliff tiles
(exact training normalization, no scene tiling / overlap blend) and show
why cliffs misclassify.

For each tile it draws the input depth, the predicted DEM, the GT DEM, the
signed error, and -- the decisive panel -- a cross-section along the
steepest line: the depth, the predicted bare-earth, and the GT bare-earth
as curves, with the actual returns scattered at their true z and coloured by
EA's ground label. If the predicted curve ROUNDS the cliff break while EA
ground points sit on the sharp edge, the DEM is the culprit (training); if
the predicted curve tracks the GT sharply and points sit on it, the scene
export is introducing the zigzag (tiling/normalization) and the fix is in
18, not the model.

    # GT-only (no trained model yet) -- does the EA-DTM GT trace the cliff?
    python scripts/21_cliff_diag.py --config configs/defra_eadtm.yaml \\
        --cell TA1874 --out-dir /root/cliff_diag --max 4

    # with a trained model, also overlay the prediction:
    python scripts/21_cliff_diag.py --config configs/defra_eadtm.yaml \\
        --ckpt /root/runs/e2e_dem_gf_eadtm/best.pt --cell TA1874
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def cross_index(gt):
    """Row/col with the largest finite GT range -> best cliff cross-section."""
    with np.errstate(all="ignore"):
        rr = np.nanmax(gt, axis=1) - np.nanmin(gt, axis=1)
        cc = np.nanmax(gt, axis=0) - np.nanmin(gt, axis=0)
    mr = np.nanmax(rr) if np.isfinite(rr).any() else -1
    mc = np.nanmax(cc) if np.isfinite(cc).any() else -1
    return (0, int(np.nanargmax(rr))) if mr >= mc else (1, int(np.nanargmax(cc)))


def build_model(cfg, ckpt, dev):
    import torch
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    m = cfg["model"]
    model = E2EDEMGF(
        point_theta=m.get("point_theta", False),
        point_context=m.get("point_context", False),
        point_context_radius_m=m.get("point_context_radius_m", 10.0),
        point_context_k=m.get("point_context_k", 32),
        encoder=m.get("encoder", "projection"),
        pillar_dim=m.get("pillar_dim", 32),
        p2p_meanflow=m.get("p2p_meanflow", False),
        mf_hidden=m.get("mf_hidden", 128),
        gf_classifier=m.get("gf_classifier", False),
        gf_temporal=m.get("gf_temporal", False),
        theta_extra_radiometry=m.get("theta_extra_radiometry", False),
        base=m["base"], learn_threshold=m.get("learn_threshold", True),
        theta_min=m["theta_min"], theta_max=m["theta_max"]).to(dev)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None,
                    help="trained checkpoint; OMIT for GT-only verification "
                         "(plots the EA-DTM GT vs returns, no model prediction)")
    ap.add_argument("--sel", default=None,
                    help="selection json of {tile_id}; optional when --cell is "
                         "given (tiles are then found under prep_root)")
    ap.add_argument("--out-dir", default="/root/cliff_diag")
    ap.add_argument("--max", type=int, default=4)
    ap.add_argument("--cell", default=None,
                    help="only tiles of this OSGB cell, e.g. TA1874")
    ap.add_argument("--gf-ground-below", type=float, default=0.1,
                    help="soft-target core: |z-EA_DTM| <= this -> groundness 1")
    ap.add_argument("--gf-soft-scale", type=float, default=0.7,
                    help="decay scale of the soft groundness above the core")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = yaml_load(a.config)
    P, tr = cfg["paths"], cfg["train"]
    px = float(cfg["projection"]["pixel_size"])
    gt_only = a.ckpt is None

    # resolve tile ids: --sel, else --cell glob, else ALL prepped tiles
    import glob
    tids = []
    if a.sel:
        sel = json.load(open(a.sel))
        tids = [s["tile_id"] for s in sel
                if a.cell is None or s["tile_id"].startswith(a.cell + "_")]
        src = "--sel" + (f" for cell {a.cell}" if a.cell else "")
    elif a.cell:
        tids = sorted(os.path.basename(d)
                      for d in glob.glob(os.path.join(P["prep_root"],
                                                      f"{a.cell}_*"))
                      if os.path.isdir(d))
        src = f"prep_root for cell {a.cell}"
        if not tids:
            print(f"[21] no prepped tiles for cell {a.cell}; falling back to "
                  f"the steepest tiles in prep_root", flush=True)
    if not tids:                       # nothing specified, or cell matched none
        tids = sorted(os.path.basename(d)
                      for d in glob.glob(os.path.join(P["prep_root"], "*"))
                      if os.path.isdir(d)
                      and os.path.exists(os.path.join(d, "gt_dem_full.npy")))
        src = "steepest tiles in prep_root"
    if not tids:
        raise SystemExit(f"[21] no tiles found ({src}) under {P['prep_root']}")
    print(f"[21] ranking {len(tids)} candidate tiles ({src}) by relief", flush=True)

    ranked = []
    for k, tid in enumerate(tids):
        gp = Path(P["prep_root"]) / tid / "gt_dem_full.npy"
        if gp.exists():
            g = np.load(gp)
            ranked.append((float(np.nanmax(g) - np.nanmin(g)), tid))
        if len(tids) > 3000 and (k + 1) % 3000 == 0:
            print(f"[21]   ranked {k + 1}/{len(tids)}...", flush=True)
    ranked.sort(reverse=True)
    chosen = [t for _, t in ranked[:a.max]]
    if not chosen:
        raise SystemExit(f"[21] tiles have no gt_dem_full.npy under "
                         f"{P['prep_root']}")
    os.makedirs(a.out_dir, exist_ok=True)

    model = ds = denormalise = torch = dev = None
    if not gt_only:
        import torch as _torch
        torch = _torch
        from e2e_dem_gf.data.dataset import DEMTileDataset
        from e2e_dem_gf.model.projection import denormalise as _dn
        denormalise = _dn
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_model(cfg, a.ckpt, dev)
        _plc = (cfg["model"].get("encoder", "projection") == "pillar")
        ds = DEMTileDataset(P["prep_root"], chosen, pixel_size=px,
                            out_size=tr["out_size"], n_points=tr["n_points"],
                            augment=False, emit_pillars=_plc,
                            emit_p2p=cfg["model"].get("p2p_meanflow", False))

    for i, tid in enumerate(chosen):
        gt = np.load(Path(P["prep_root"]) / tid / "gt_dem_full.npy")
        depth = np.load(Path(P["prep_root"]) / tid / "depth_full.npy")
        z = np.load(Path(P["prep_root"]) / tid / "pts.npz")
        xyz = z["xyz"]; lab = z["labels"]                    # 0=ground,1=NG
        pred = None
        if not gt_only:
            b = ds[i]
            ztop = float(b["ztop"]); zfloor = float(b["zfloor"])
            pp = None
            if "pp_xy" in b:
                pp = (b["pp_xy"].to(dev).float(), b["pp_attr"].to(dev).float(),
                      torch.zeros(b["pp_xy"].shape[0], dtype=torch.long,
                                  device=dev))
            with torch.no_grad():
                out = model(b["input"][None].to(dev), pp=pp)
            Y = out["Y"][0, 0].float().cpu().numpy()
            pred = denormalise(Y, ztop) + zfloor             # absolute m

        axis, idx = cross_index(gt)
        dist = np.arange(gt.shape[1 - axis]) * px
        dep_l = depth[idx, :] if axis == 0 else depth[:, idx]
        gt_l = gt[idx, :] if axis == 0 else gt[:, idx]
        prd_l = (None if pred is None
                 else (pred[idx, :] if axis == 0 else pred[:, idx]))
        gx = np.clip((xyz[:, 0] / px).astype(int), 0, gt.shape[1] - 1)
        gy = np.clip((xyz[:, 1] / px).astype(int), 0, gt.shape[0] - 1)
        _hh = xyz[:, 2] - gt[gy, gx]          # height above EA DTM (m)
        _exc = np.maximum(0.0, np.abs(_hh) - a.gf_ground_below)
        _tv = np.exp(-(_exc / max(a.gf_soft_scale, 1e-6)) ** 2)  # soft target
        state = np.where(_tv >= 0.7, 0, np.where(_tv <= 0.3, 2, 1))
        on = (np.abs(gy - idx) <= 1) if axis == 0 else (np.abs(gx - idx) <= 1)
        pal = (gx if axis == 0 else gy)[on] * px
        pz = xyz[on, 2]; st = state[on]

        panels = [(depth, "input depth (max-z)"), (gt, "GT DEM (EA DTM)")]
        if pred is not None:
            panels += [(pred, "predicted DEM"), (pred - gt, "pred - GT")]
        ncol = len(panels)
        fig = plt.figure(figsize=(5 * ncol, 9))
        for j, (img, ttl) in enumerate(panels):
            ax = fig.add_subplot(2, ncol, j + 1)
            iserr = ttl.startswith("pred -")
            cm = "RdBu_r" if iserr else "terrain"
            vlim = dict(vmin=-2, vmax=2) if iserr else {}
            im = ax.imshow(img, cmap=cm, origin="lower", **vlim)
            if axis == 0:
                ax.axhline(idx, color="k", lw=0.6)
            else:
                ax.axvline(idx, color="k", lw=0.6)
            ax.set_title(ttl, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046)
        ax = fig.add_subplot(2, 1, 2)
        ax.plot(dist, dep_l, color="0.6", lw=1.0, label="depth (max-z)")
        ax.plot(dist, gt_l, color="k", lw=1.4, label="GT bare-earth (EA DTM)")
        if prd_l is not None:
            ax.plot(dist, prd_l, "--", color="firebrick", lw=1.4,
                    label="predicted bare-earth")
        ax.scatter(pal[st == 0], pz[st == 0], s=4, c="green",
                   label="groundness>=0.7", alpha=0.5)
        ax.scatter(pal[st == 1], pz[st == 1], s=4, c="0.5",
                   label="soft (0.3-0.7)", alpha=0.4)
        ax.scatter(pal[st == 2], pz[st == 2], s=4, c="orange",
                   label="groundness<=0.3", alpha=0.5)
        ax.set_xlabel("distance along steepest line (m)")
        ax.set_ylabel("elevation (m)")
        ax.set_title(f"{tid}  cross-section -- does the GT bare-earth trace the "
                     f"cliff face where the returns are?")
        ax.legend(loc="best", fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout()
        outp = os.path.join(a.out_dir, f"{tid}_cliffdiag.png")
        fig.savefig(outp, dpi=110, bbox_inches="tight")
        plt.close(fig)
        msg = f"  {tid}: GT range {np.nanmax(gt) - np.nanmin(gt):.1f} m"
        if pred is not None:
            msg += (f", |pred-GT| med "
                    f"{float(np.nanmedian(np.abs(pred - gt))):.2f} m")
        print(msg + f" -> {os.path.basename(outp)}")
    print(f"[21] wrote {len(chosen)} cliff diagnostic(s) to {a.out_dir} "
          f"({'GT-only' if gt_only else 'with prediction'})")


def yaml_load(path):
    import yaml
    return yaml.safe_load(open(path))


if __name__ == "__main__":
    main()
