"""Save depth-input / network-output / GT as a side-by-side image for a few tiles,
so we can SEE whether the network is producing flat output (mode collapse) or
structured-but-wrong output. Run on the box.

    python scripts/dump_prediction.py --config configs/defra.yaml --ckpt /root/runs/e2e_dem_gf/best.pt --n 6
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/defra.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="/root/pred_dump.png")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); P = cfg["paths"]
    import torch
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    from e2e_dem_gf.data.dataset import DEMTileDataset
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = E2EDEMGF(point_theta=cfg["model"].get("point_theta", False), point_context=cfg["model"].get("point_context", False), point_context_radius_m=cfg["model"].get("point_context_radius_m", 10.0), point_context_k=cfg["model"].get("point_context_k", 32), encoder=cfg["model"].get("encoder", "projection"), pillar_dim=cfg["model"].get("pillar_dim", 32), theta_extra_radiometry=cfg["model"].get("theta_extra_radiometry", False), base=cfg["model"]["base"],
                     learn_threshold=cfg["model"].get("learn_threshold", True),
                     theta_min=cfg["model"]["theta_min"], theta_max=cfg["model"]["theta_max"]).to(dev)
    model.load_state_dict(ck["model"], strict=False); model.eval()
    val = json.loads(Path(P["split_json"]).read_text()).get("val", [])
    ds = DEMTileDataset(P["prep_root"], val, pixel_size=cfg["projection"]["pixel_size"],
                        out_size=cfg["train"]["out_size"], n_points=cfg["train"]["n_points"],
                        augment=False)
    nn_ = min(a.n, len(ds))
    fig, axes = plt.subplots(nn_, 4, figsize=(14, 3.2 * nn_))
    if nn_ == 1: axes = axes[None]
    for i in range(nn_):
        b = ds[i]
        xin = b["input"][None].to(dev)
        with torch.no_grad():
            out = model(xin)
        din = b["depth"][0].cpu().numpy()
        Y = out["Y"][0, 0].float().cpu().numpy()
        gt = b["gt"][0].cpu().numpy()
        err = Y - gt
        for j, (img, ttl, cm) in enumerate([
            (din, "depth input (norm)", "viridis"),
            (Y, "network Y (norm)", "terrain"),
            (gt, "GT bare-earth (norm)", "terrain"),
            (err, "Y - GT", "RdBu")]):
            ax = axes[i, j]
            vmin, vmax = (-1, 1) if j < 3 else (-1, 1)
            im = ax.imshow(img, cmap=cm, vmin=vmin, vmax=vmax)
            ax.set_title(f"{ttl}\n[{img.min():.2f},{img.max():.2f}] std={img.std():.3f}", fontsize=8)
            ax.axis("off"); plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110, bbox_inches="tight")
    print(f"saved {a.out}")
    # also print the std of Y vs GT -- the key number for mode collapse
    print("\nStd(Y) vs Std(GT) per tile (mode collapse if Std(Y) << Std(GT)):")
    for i in range(nn_):
        b = ds[i]
        with torch.no_grad():
            Y = model(b["input"][None].to(dev))["Y"][0,0].float().cpu().numpy()
        gt = b["gt"][0].cpu().numpy()
        print(f"  tile {i}: std(Y)={Y.std():.3f}  std(GT)={gt.std():.3f}  "
              f"ratio={Y.std()/max(gt.std(),1e-6):.2f}")


if __name__ == "__main__":
    main()
