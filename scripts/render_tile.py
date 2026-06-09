"""Render the standard validation panel(s) for NAMED tile(s) with a checkpoint.

Drives the exact train-time validate() pathway on a 1..N-tile loader, so the
output is identical in style and metric definitions to val_images/ and
val_tiles/*.csv: 2x5 panel (inputs / signed error + hatch / theta field /
checkpoint histogram / centre-line profile) plus the printed metric suite.

    python scripts/render_tile.py --config configs/defra.yaml \
        --ckpt /root/runs/e2e_dem_gf/best.pt \
        --tile SJ5278_P_10920_20170510_20170510.copc__r2c1

Several tiles: pass --tile A B C. Panels land in <out_dir>/tile_panels/
(override with --out). Uses the checkpoint's ["model"] weights, so best.pt,
last.pt and ckpt_NNNN.pt all work.
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from e2e_dem_gf.data.dataset import pp_collate as _pp_collate
from functools import partial as _partial
DataLoader = _partial(DataLoader, collate_fn=_pp_collate)

from e2e_dem_gf.data.dataset import DEMTileDataset  # noqa: E402
from e2e_dem_gf.model.e2e_model import E2EDEMGF  # noqa: E402
from train import validate, denorm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tile", required=True, nargs="+",
                    help="tile_id(s) exactly as in the manifest / val_tiles CSVs")
    ap.add_argument("--out", default=None,
                    help="output dir (default: <paths.out_dir>/tile_panels)")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    P, tr = cfg["paths"], cfg["train"]
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # authoritative scene names from the manifest (same read as train.py)
    scene_of = {}
    try:
        for r in csv.DictReader(open(P["manifest"])):
            scene_of[r["tile_id"]] = (r.get("scene_name")
                                      or str(r.get("scene", "?")))
    except Exception:
        scene_of = {}

    ds = DEMTileDataset(P["prep_root"], list(args.tile),
                        pixel_size=cfg["projection"]["pixel_size"],
                        out_size=tr["out_size"], n_points=tr["n_points"],
                        emit_support=True, augment=False,
                        drop_page_cache="never",
                        radiometry=cfg["model"].get("generator_radiometry",
                                                    True),
                        cover_dilate_m=cfg.get("infer", {})
                                          .get("cover_dilate_m", 5.0),
                        point_context_radius_m=(
                            float(cfg["model"].get("point_context_radius_m",
                                                   10.0))
                            if (cfg["model"].get("point_context", False)
                                and cfg["model"].get("point_theta", False))
                            else None),
                        point_context_k=int(
                            cfg["model"].get("point_context_k", 32)),
                        emit_pillars=(cfg["model"].get("encoder",
                                                       "projection")
                                      == "pillar"),
                        emit_p2p=cfg["model"].get("p2p_meanflow",
                                                  False))
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    use_radio = cfg["model"].get("generator_radiometry", True)
    model = E2EDEMGF(point_theta=cfg["model"].get("point_theta", False), point_context=cfg["model"].get("point_context", False), point_context_radius_m=cfg["model"].get("point_context_radius_m", 10.0), point_context_k=cfg["model"].get("point_context_k", 32), encoder=cfg["model"].get("encoder", "projection"), pillar_dim=cfg["model"].get("pillar_dim", 32), p2p_meanflow=cfg["model"].get("p2p_meanflow", False), mf_hidden=cfg["model"].get("mf_hidden", 128), gf_classifier=cfg["model"].get("gf_classifier", False), gf_temporal=cfg["model"].get("gf_temporal", False), theta_extra_radiometry=cfg["model"].get("theta_extra_radiometry", False), base=cfg["model"]["base"],
                     learn_threshold=cfg["model"]["learn_threshold"],
                     theta_min=cfg["model"]["theta_min"],
                     theta_max=cfg["model"]["theta_max"],
                     in_ch=3 if use_radio else 1).to(dev)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    ep = ck.get("epoch")
    print(f"[render_tile] {args.ckpt}"
          + (f" (epoch {ep})" if ep is not None else "")
          + f" on {dev}; tiles: {', '.join(args.tile)}", flush=True)

    out_dir = Path(args.out or (Path(P["out_dir"]) / "tile_panels"))
    out_dir.mkdir(parents=True, exist_ok=True)

    amp = dev.startswith("cuda")
    autocast = lambda: torch.autocast(device_type=dev.split(":")[0],  # noqa: E731
                                      dtype=torch.bfloat16, enabled=amp)
    vm = validate(model, dl, dev, autocast, denorm,
                  (None if cfg["train"].get("joint_theta", False)
                   else cfg.get("infer", {}).get("theta_scalar", 0.5)),
                  scene_of=scene_of, img_dir=str(out_dir), epoch=ep,
                  pixel_size=cfg["projection"]["pixel_size"],
                  images_per_scene=len(args.tile),
                  theta_range=((float(cfg["model"].get("theta_min", 0.1)),
                                float(cfg["model"]["theta_max"]))
                               if cfg["model"].get("theta_max", 0.9)
                               is not None else None))
    print(f"[render_tile] OA={vm.get('OA', float('nan')):.2f}  "
          f"mIoU={vm.get('mIoU', float('nan')):.2f}  "
          f"(operative; ablation lines above give the "
          f"w/o-context and field counterfactuals)", flush=True)

    for trow in vm.get("tiles", []):
        print("[render_tile] " + "  ".join(f"{k}={v}"
                                           for k, v in trow.items()),
              flush=True)
    print(f"[render_tile] panel(s) written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
