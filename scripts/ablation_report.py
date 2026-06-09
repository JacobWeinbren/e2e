"""Three-way GF ablation over the run's own held-out validation tiles.

Reads tile ids + scenes from the newest val_tiles/ep_*.csv in the run dir
(exactly the split training validates on), runs the train-time validate()
per scene, and prints a pooled table:

  OA_operative | OA_without-column-attention | OA_field-counterfactual
  dCTX  = operative - without-context   (column attention's contribution)
  dHEAD = operative - field             (whole point head incl. context)

    python scripts/ablation_report.py --config configs/defra_pillar.yaml \
        --ckpt /root/runs/e2e_dem_gf_pillar/last.pt --device cpu

--per-scene-max N tiles per scene (default 10; 0 = all held-out tiles).
"""
from __future__ import annotations
import argparse
import csv
import glob
import random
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
    ap.add_argument("--csv", default=None,
                    help="val_tiles CSV (default: newest in <out_dir>/val_tiles)")
    ap.add_argument("--per-scene-max", type=int, default=10,
                    help="tiles per scene (0 = all held-out tiles)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    P, tr = cfg["paths"], cfg["train"]
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    csv_path = args.csv or (sorted(glob.glob(
        str(Path(P["out_dir"]) / "val_tiles" / "ep_*.csv")) or [None])[-1])
    assert csv_path, "no val_tiles/ep_*.csv found -- run at least one validation"
    by_scene = {}
    for r in csv.DictReader(open(csv_path)):
        by_scene.setdefault(r["scene"], []).append(r["tile_id"])
    rng = random.Random(args.seed)
    for sc in by_scene:
        ids = sorted(set(by_scene[sc]))
        if args.per_scene_max and len(ids) > args.per_scene_max:
            ids = rng.sample(ids, args.per_scene_max)
        by_scene[sc] = sorted(ids)

    scene_of = {}
    try:
        for r in csv.DictReader(open(P["manifest"])):
            scene_of[r["tile_id"]] = (r.get("scene_name")
                                      or str(r.get("scene", "?")))
    except Exception:
        scene_of = {}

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
    print(f"[ablation] {args.ckpt} (epoch {ep}) on {dev}; split: {csv_path}; "
          f"tiles/scene = {args.per_scene_max or 'ALL'}; seed {args.seed}",
          flush=True)

    amp = dev.startswith("cuda")
    autocast = lambda: torch.autocast(device_type=dev.split(":")[0],  # noqa: E731
                                      dtype=torch.bfloat16, enabled=amp)
    th_scalar = (None if cfg["train"].get("joint_theta", False)
                 else cfg.get("infer", {}).get("theta_scalar", 0.5))
    theta_range = ((float(cfg["model"].get("theta_min", 0.1)),
                    float(cfg["model"]["theta_max"]))
                   if cfg["model"].get("theta_max", 0.9) is not None else None)

    rows, pooled = [], {"op_corr": 0, "op_tot": 0, "nc_corr": 0, "nc_tot": 0,
                        "cf_corr": 0, "cf_tot": 0}
    pooled_tiles = 0
    for sc in sorted(by_scene):
        ids = by_scene[sc]
        ds = DEMTileDataset(P["prep_root"], ids,
                            pixel_size=cfg["projection"]["pixel_size"],
                            out_size=tr["out_size"], n_points=tr["n_points"],
                            emit_support=True, augment=False,
                            drop_page_cache="never",
                            radiometry=use_radio,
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
        print(f"[ablation] --- scene {sc}: {len(ids)} tiles ---", flush=True)
        vm = validate(model, dl, dev, autocast, denorm, th_scalar,
                      scene_of=scene_of, img_dir=None, epoch=ep,
                      pixel_size=cfg["projection"]["pixel_size"],
                      images_per_scene=0, theta_range=theta_range)
        ab = vm.get("ablate", {})
        tl = vm.get("tiles", [])
        ck_rmse = (sum(float(t0["ckpt_rmse_m"]) for t0 in tl) / len(tl)
                   if tl else float("nan"))
        rows.append((sc, len(ids), ab, vm.get("OA", float("nan")), ck_rmse))
        for k in pooled:
            pooled[k] += int(ab.get(k, 0))
        pooled_tiles += len(ids)

    def pct(c, n):
        return 100.0 * c / n if n else float("nan")

    hdr = (f"{'scene':<12} {'tiles':>5} {'points':>9} {'OA_oper':>8} "
           f"{'OA_noctx':>9} {'dCTX':>7} {'OA_field':>9} {'dHEAD':>7} "
           f"{'ckptRMSE':>9}")
    print("\n[ablation] ===== three-way GF ablation (held-out val tiles) =====")
    print(hdr)
    for sc, n, ab, _oa, ckr in rows:
        op = pct(ab.get("op_corr", 0), ab.get("op_tot", 0))
        nc = pct(ab.get("nc_corr", 0), ab.get("nc_tot", 0))
        cf = pct(ab.get("cf_corr", 0), ab.get("cf_tot", 0))
        print(f"{sc:<12} {n:>5} {ab.get('op_tot', 0):>9} {op:>8.2f} "
              f"{nc:>9.2f} {op - nc:>+7.2f} {cf:>9.2f} {op - cf:>+7.2f} "
              f"{ckr:>9.3f}")
    op = pct(pooled["op_corr"], pooled["op_tot"])
    nc = pct(pooled["nc_corr"], pooled["nc_tot"])
    cf = pct(pooled["cf_corr"], pooled["cf_tot"])
    print(f"{'POOLED':<12} {pooled_tiles:>5} {pooled['op_tot']:>9} "
          f"{op:>8.2f} {nc:>9.2f} {op - nc:>+7.2f} {cf:>9.2f} "
          f"{op - cf:>+7.2f} {'':>9}")
    print("[ablation] dCTX = column attention's contribution; "
          "dHEAD = whole point head vs field. Negative = hurting.",
          flush=True)


if __name__ == "__main__":
    main()
