"""Diagnose why village RMSE is high. Inspects real preprocessed tiles +
optionally runs the trained model on them, printing ztop / GT range / DEM range /
NaN fractions / actual metric error. Run on the box with the data.

    python scripts/diagnose_tiles.py --config configs/defra.yaml --n 8
    python scripts/diagnose_tiles.py --config configs/defra.yaml --n 8 --ckpt /root/runs/e2e_dem_gf/best.pt
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/defra.yaml")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--ckpt", default=None, help="if given, run the model and show real DEM error")
    ap.add_argument("--scene", default=None, help="filter to a scene name substring, e.g. Village")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); P = cfg["paths"]
    prep = Path(P["prep_root"])

    # pick val tiles, grouped by scene
    val = json.loads(Path(P["split_json"]).read_text()).get("val", [])
    scene_of = {}
    import csv
    for r in csv.DictReader(open(P["manifest"])):
        scene_of[r["tile_id"]] = r.get("scene_name", r.get("scene", "?"))

    shown = 0
    print(f"{'tile':40s} {'scene':12s} {'ztop':>7} {'gt_min':>7} {'gt_max':>7} "
          f"{'dep_min':>7} {'dep_max':>7} {'gtNaN%':>6}")
    for tid in val:
        d = prep / tid
        if not (d / "gt_dem_full.npy").exists():
            continue
        sc = str(scene_of.get(tid, "?"))
        if a.scene and a.scene.lower() not in sc.lower():
            continue
        gt = np.load(d / "gt_dem_full.npy")
        dep = np.load(d / "depth_full.npy")
        gt_nan = 100.0 * np.isnan(gt).mean()
        gtv = gt[np.isfinite(gt)]
        zfloor = float(min(np.nanmin(dep), np.nanmin(gt)))
        ztop = float(max((dep - zfloor).max(), (np.nanmax(gt) - zfloor), 1e-3))
        print(f"{tid[:40]:40s} {sc[:12]:12s} {ztop:7.2f} "
              f"{(gtv.min() if gtv.size else float('nan')):7.2f} "
              f"{(gtv.max() if gtv.size else float('nan')):7.2f} "
              f"{dep.min():7.2f} {dep.max():7.2f} {gt_nan:6.1f}")
        shown += 1
        if shown >= a.n:
            break

    if a.ckpt:
        print("\n--- running model on one tile to measure REAL metric error ---")
        import torch
        from e2e_dem_gf.model.e2e_model import E2EDEMGF
        from e2e_dem_gf.model.projection import denormalise
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        model = E2EDEMGF(point_theta=cfg["model"].get("point_theta", False), point_context=cfg["model"].get("point_context", False), point_context_radius_m=cfg["model"].get("point_context_radius_m", 10.0), point_context_k=cfg["model"].get("point_context_k", 32), encoder=cfg["model"].get("encoder", "projection"), pillar_dim=cfg["model"].get("pillar_dim", 32), theta_extra_radiometry=cfg["model"].get("theta_extra_radiometry", False), base=cfg["model"]["base"],
                         learn_threshold=cfg["model"].get("learn_threshold", True),
                         theta_min=cfg["model"]["theta_min"],
                         theta_max=cfg["model"]["theta_max"]).to(dev)
        model.load_state_dict(ck["model"], strict=False); model.eval()
        # use the same dataset path as training
        from e2e_dem_gf.data.dataset import DEMTileDataset
        ds = DEMTileDataset(P["prep_root"], val, pixel_size=cfg["projection"]["pixel_size"],
                            out_size=cfg["train"]["out_size"],
                            n_points=cfg["train"]["n_points"], augment=False)
        for idx in range(min(a.n, len(ds))):
            b = ds[idx]
            xin = b["input"][None].to(dev); depth = b["depth"][None].to(dev); ztop = b["ztop"].to(dev)
            gt = b["gt"][None].to(dev)
            with torch.no_grad():
                out = model(xin)
            dem_m = denormalise(out["Y"][0,0].float().cpu().numpy(), float(ztop))
            gt_m = denormalise(gt[0,0].float().cpu().numpy(), float(ztop))
            fin = np.isfinite(gt_m)
            err = np.sqrt(np.mean((dem_m[fin] - gt_m[fin])**2)) if fin.any() else float("nan")
            ynorm = out["Y"][0,0].float().cpu().numpy()
            print(f"  tile {idx}: ztop={float(ztop):6.2f}  RMSE={err:7.3f} m  "
                  f"Y_norm[min,mean,max]=[{ynorm.min():.2f},{ynorm.mean():.2f},{ynorm.max():.2f}]  "
                  f"gt_norm[min,mean,max]=[{gt[0,0].min():.2f},{gt[0,0].float().mean():.2f},{gt[0,0].max():.2f}]")


if __name__ == "__main__":
    main()
